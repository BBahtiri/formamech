"""The peak stress of a part, followed onto finer meshes until it holds."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.certify.part_check import (
    CornerNeed,
    PartRequirement,
    classify_verdict,
    corner_needs,
    run_part_check,
)
from piginot.certify.peak_stress_3d import (
    HOLDS_WITHIN,
    MOST_MESHES,
    PeakOnMesh,
    PeakStudy,
    SharpCorner,
    cut_finer,
    finer_from_step,
    follow_peak,
    not_checked,
    same_part,
)
from piginot.certify.sharp_corners import corner_exponent
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemResult3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    CellType3D,
    make_brick_tet4_mesh,
)
from piginot.geometry.refinement_3d import longest_edges
from piginot.harness import HarnessBudget, circuit_breaker

# An L of two plates, 6 mm thick, with a sharp inner edge along y at (6, 6).
ARM = 24.0
THICK = 6.0


@pytest.fixture(scope="module")
def ell() -> CanonicalMesh3D:
    """The L, cut out of a brick mesh whose element faces lie on its sides."""
    brick = make_brick_tet4_mesh(lx=ARM, ly=THICK, lz=ARM, nx=8, ny=2, nz=8)
    nodes = np.asarray(brick.nodes)
    cells = np.asarray(brick.cells)
    middle = nodes[cells].mean(axis=1)
    cells = cells[(middle[:, 0] < THICK) | (middle[:, 2] < THICK)]
    used, at = np.unique(cells, return_inverse=True)
    nodes, cells = nodes[used], at.reshape(-1, 4)

    faces = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    surface = faces[np.sort(first[count == 1])]
    centre = nodes[surface].mean(axis=1)
    sides = {
        "bottom": centre[:, 2] < 1e-9,
        "top": centre[:, 2] > ARM - 1e-9,
        "back": centre[:, 0] < 1e-9,
        "tip": centre[:, 0] > ARM - 1e-9,
        "left": centre[:, 1] < 1e-9,
        "right": centre[:, 1] > THICK - 1e-9,
        "inner-up": (abs(centre[:, 0] - THICK) < 1e-9) & (centre[:, 2] > THICK),
        "inner-out": (abs(centre[:, 2] - THICK) < 1e-9) & (centre[:, 0] > THICK),
    }
    assert sum(int(np.sum(on)) for on in sides.values()) == len(surface)
    return CanonicalMesh3D(
        nodes=tuple((float(x), float(y), float(z)) for x, y, z in nodes),
        cells=tuple(tuple(int(i) for i in c) for c in cells),
        cell_type=CellType3D.TET4,
        surface_triangles=tuple(tuple(int(i) for i in f) for f in surface),  # type: ignore[misc]
        semantic_face_tags={
            name: tuple(int(i) for i in np.flatnonzero(on))
            for name, on in sides.items()
        },
    )


HELD = (DirichletBC3D("clamp", ("top",), ("x", "y", "z"), (0.0, 0.0, 0.0)),)
PULLED = (TractionBC3D("load", ("tip",), (0.0, 0.0, -1.0)),)


def _result(mesh: CanonicalMesh3D, stress: np.ndarray, **kw) -> FemResult3D:  # type: ignore[no-untyped-def]
    n = len(mesh.nodes)
    values: dict[str, object] = {
        "request_id": "made-up",
        "backend_name": "made-up",
        "mesh_id": mesh.mesh_id,
        "converged": True,
        "nodal_displacement": np.zeros((n, 3)),
        "nodal_von_mises_mpa": stress,
        "reactions_n": {},
        "total_strain_energy_n_mm": 1.0,
        "external_work_n_mm": 2.0,
        "min_det_f": 1.0,
        "max_displacement_mm": 0.0,
        "peak_von_mises_mpa": float(np.max(stress)),
        "final_residual_norm": 0.0,
        "total_newton_iterations": 1,
        "wall_time_s": 0.1,
    }
    return FemResult3D(**{**values, **kw})  # type: ignore[arg-type]


#: A place on a flat side, away from every edge.
SMOOTH = np.asarray((3.0, 0.0, 13.0))


def _stress(mesh: CanonicalMesh3D, *, corner: float, error: float = 0.02) -> np.ndarray:
    """A smooth peak of 100 MPa that coarse elements show too low, and a sharp corner."""
    nodes = np.asarray(mesh.nodes)
    centres, sizes = longest_edges(mesh)
    size = sizes[np.argmin(np.linalg.norm(centres - SMOOTH, axis=1))]
    away = np.linalg.norm(nodes - SMOOTH, axis=1)
    smooth = 100.0 * (1.0 - error * size) / (1.0 + (away / 4.0) ** 2)
    at = np.hypot(nodes[:, 0] - THICK, nodes[:, 2] - THICK)
    near = sizes[np.argmin(np.linalg.norm(centres[:, [0, 2]] - THICK, axis=1))]
    return np.maximum(smooth, corner * np.maximum(at, 0.3 * near) ** -0.45)


def _study(mesh: CanonicalMesh3D, *, corner: float = 1.0, **kw):  # type: ignore[no-untyped-def]
    error = kw.pop("error", 0.02)
    solved: list[CanonicalMesh3D] = []

    def solve(other: CanonicalMesh3D, start: np.ndarray) -> FemResult3D:
        assert start.shape == (len(other.nodes), 3)
        solved.append(other)
        return _result(other, _stress(other, corner=corner, error=error))

    study = follow_peak(
        mesh,
        _result(mesh, _stress(mesh, corner=corner, error=error)),
        **{
            "dirichlet_bcs": HELD,
            "loaded_faces": ("tip",),
            "solve": solve,
            **kw,
        },
    )
    return study, solved


# ---- how the study goes on and where it ends --------------------------------------------


def test_a_smooth_peak_holds_after_two_finer_meshes(ell: CanonicalMesh3D) -> None:
    study, solved = _study(ell)
    assert study.status == "HOLDS"
    assert study.stopped is None
    assert study.solves == len(solved) >= 2
    values = [m.stress_mpa for m in study.on_meshes]
    assert values == sorted(values)
    assert abs(study.change or 1.0) <= HOLDS_WITHIN
    assert values[-1] == pytest.approx(100.0, rel=0.03)
    assert values[-1] * (1.0 + 2.0 * study.may_still_rise_by) >= 99.0
    assert study.on_meshes[-1].xyz_mm == pytest.approx(tuple(SMOOTH), abs=1.0)
    # Small elements where the peak is, and few of them.
    sizes = [m.element_size_mm for m in study.on_meshes]
    assert sizes[-1] < 0.5 * sizes[0]
    # The clamp can never give a number at its edge, so that is left out from the start.
    assert [(a.kind, a.faces) for a in study.set_aside] == [("support_edge", ("top",))]
    doc = study.document()
    assert doc["meshed_from"] == "cut_elements"
    assert len(doc["on_meshes"]) == study.solves + 1


def test_a_sharp_inner_corner_has_no_number_and_the_rest_keeps_its_own(
    ell: CanonicalMesh3D,
) -> None:
    study, _ = _study(ell, corner=90.0)
    assert study.status == "HOLDS"
    (corner,) = (a for a in study.set_aside if a.kind == "sharp_corner")
    assert set(corner.faces) == {"inner-up", "inner-out"}
    assert corner.angle_deg == pytest.approx(270.0, abs=0.5)
    assert list(corner.stress_mpa) == sorted(corner.stress_mpa)
    assert corner.stress_mpa[-1] > 1.2 * corner.stress_mpa[0]
    # What is left is the smooth peak, and it holds.
    assert study.on_meshes[-1].stress_mpa == pytest.approx(100.0, rel=0.05)
    # Under any other load each sharp corner can be read as well, set aside or not.
    finest = study.finest_mesh
    assert finest is not None
    (there,) = study.corners(_result(finest, 3.0 * _stress(finest, corner=90.0)))
    assert set(there.faces) == {"inner-up", "inner-out"}
    assert there.stress_mpa == pytest.approx(3.0 * corner.stress_mpa[-1])
    assert np.hypot(there.xyz_mm[0] - THICK, there.xyz_mm[2] - THICK) < corner.within_mm


def test_the_edges_of_a_load_are_set_aside_only_when_the_stress_rises_there(
    ell: CanonicalMesh3D,
) -> None:
    def rising(mesh: CanonicalMesh3D) -> np.ndarray:
        nodes = np.asarray(mesh.nodes)
        centres, sizes = longest_edges(mesh)
        edge = np.asarray((ARM, 3.0, THICK))
        near = sizes[np.argmin(np.linalg.norm(centres - edge, axis=1))]
        away = np.hypot(nodes[:, 0] - ARM, nodes[:, 2] - THICK)
        return 200.0 * np.maximum(away, 0.3 * near) ** -0.45

    def solve(other: CanonicalMesh3D, _start: np.ndarray) -> FemResult3D:
        return _result(other, np.maximum(rising(other), _stress(other, corner=1.0)))

    study = follow_peak(
        ell,
        _result(ell, np.maximum(rising(ell), _stress(ell, corner=1.0))),
        dirichlet_bcs=HELD,
        loaded_faces=("tip",),
        solve=solve,
    )
    kinds = [(a.kind, a.faces) for a in study.set_aside]
    assert kinds == [("support_edge", ("top",)), ("load_edge", ("tip",))]


def test_the_study_ends_with_what_it_has_when_it_may_not_go_on(
    ell: CanonicalMesh3D,
) -> None:
    never_done = {"error": 0.12}  # still changes on every mesh it gets to

    few, _ = _study(ell, max_nodes=len(ell.nodes) + 1, **never_done)
    assert (few.status, few.solves) == ("STILL_CHANGES", 0)

    def out_of_budget(_mesh: CanonicalMesh3D, _start: np.ndarray) -> FemResult3D:
        raise ValueError("the solve budget is used up")

    broke, _ = _study(ell, solve=out_of_budget)
    assert (broke.status, broke.solves) == ("STILL_CHANGES", 0)
    assert broke.stopped == "the solve budget is used up"

    late, _ = _study(ell, deadline=10.0, clock=lambda: 9.9)
    assert late.solves == 0
    assert "time" in str(late.stopped)
    # A solve on the mesh of the part takes 0.1 s, one on the next mesh longer for each of
    # its nodes. The same time is enough for one more solve, and not for three.
    just = _study(ell)[1][0]
    one_more = 0.1 * len(just.nodes) / len(ell.nodes)
    enough, _ = _study(ell, deadline=1.5 * one_more, clock=lambda: 0.0)
    assert enough.solves >= 2
    reserved, _ = _study(
        ell, deadline=1.5 * one_more, solves_after=2, clock=lambda: 0.0
    )
    assert reserved.solves == 0
    too_large, _ = _study(ell, deadline=0.9 * one_more, clock=lambda: 0.0)
    assert too_large.solves == 0
    assert f"too short for a mesh of {len(just.nodes)} nodes" in str(too_large.stopped)

    # A solve that took far longer than expected leaves no time for those of the caller on
    # its mesh, so they get the mesh before it.
    now = [0.0]

    def slow(other: CanonicalMesh3D, _start: np.ndarray) -> FemResult3D:
        now[0] += 10.0 * one_more
        return _result(other, _stress(other, corner=1.0, error=0.02))

    left, _ = _study(
        ell, deadline=20.0 * one_more, solves_after=2, solve=slow, clock=lambda: now[0]
    )
    assert (left.status, left.solves, len(left.on_meshes)) == ("STILL_CHANGES", 1, 1)
    assert "changed loads on a mesh of" in str(left.stopped)

    refused, _ = _study(ell, refuse=lambda _m: "a sliver")
    assert refused.solves == 0
    assert "a sliver" in str(refused.stopped)

    def fails(other: CanonicalMesh3D, _start: np.ndarray) -> FemResult3D:
        bad = _result(other, np.zeros(len(other.nodes)))
        return replace(bad, converged=False, reason="Newton gave up")

    failed, _ = _study(ell, solve=fails)
    assert "Newton gave up" in str(failed.stopped)
    assert failed.finest_mesh is ell


def test_a_peak_that_goes_on_rising_is_not_said_to_hold(ell: CanonicalMesh3D) -> None:
    meshes = 0

    def solve(other: CanonicalMesh3D, _start: np.ndarray) -> FemResult3D:
        nonlocal meshes
        meshes += 1
        return _result(other, _stress(other, corner=1.0) * 1.08**meshes)

    study, _ = _study(ell, solve=solve, max_nodes=30_000)
    assert study.status == "STILL_CHANGES"
    assert study.solves == meshes <= MOST_MESHES
    assert study.may_still_rise_by == pytest.approx(2.0 * (study.change or 0.0))


# ---- the verdict ------------------------------------------------------------------------

REQ = PartRequirement(allowable_von_mises_mpa=200.0, safety_factor_target=2.0)


def _peak(status: str, *stress: float) -> PeakStudy:
    return PeakStudy(
        status=status,  # type: ignore[arg-type]
        stopped=None if status == "HOLDS" else "the time of the call was over",
        on_meshes=tuple(
            PeakOnMesh(100, 1.0, value, (0.0, 0.0, 0.0)) for value in stress
        ),
        set_aside=(),
        solves=max(0, len(stress) - 1),
        meshed_from="cad_file",
    )


def _corner(radius: float) -> CornerNeed:
    return CornerNeed(
        faces=("face-1", "face-2"),
        angle_deg=270.0,
        xyz_mm=(0.0, 0.0, 0.0),
        element_size_mm=0.5,
        stress_mpa={"nominal": 300.0},
        radius_mm=radius,
    )


HELD_PEAK = _peak("HOLDS", 88.0, 90.0, 91.0)


@pytest.mark.parametrize(
    ("sf", "peak", "corners", "verdict", "says"),
    [
        (2.2, HELD_PEAK, (), "PASS", "holds"),
        (2.01, _peak("HOLDS", 95.0, 97.0, 99.5), (), "NEAR_MISS", "as much again"),
        (2.2, HELD_PEAK, (_corner(0.9),), "UNPROVEN", "needs about 0.9 mm"),
        (2.2, HELD_PEAK, (_corner(0.0321),), "PASS", "a radius of 0.033 mm or more"),
        (1.0, HELD_PEAK, (_corner(0.9),), "FAIL", "needs about 0.9 mm"),
        (2.2, _peak("STILL_CHANGES", 70.0, 91.0), (), "UNPROVEN", "not hold yet"),
        (9.0, _peak("STILL_CHANGES", 18.0, 20.0, 22.0), (), "PASS", "still rises"),
        (2.2, not_checked("asked", not_wanted=True), (), "PASS", "this mesh only"),
        (2.2, not_checked("60066 nodes"), (), "UNPROVEN", "be higher: 60066 nodes"),
        (1.8, not_checked("60066 nodes"), (), "NEAR_MISS", "be higher (60066 nodes)"),
        (2.2, not_checked("why"), (_corner(0.9),), "UNPROVEN", "needs about 0.9 mm"),
        (0.5, _peak("HOLDS", 390.0, 398.0, 400.0), (), "FAIL", "below"),
    ],
)
def test_verdict_with_the_study(
    sf: float,
    peak: PeakStudy,
    corners: tuple[CornerNeed, ...],
    verdict: str,
    says: str,
) -> None:
    got, reasons = classify_verdict(
        requirement=REQ,
        nominal_sf=sf,
        held_out=(("overload", sf, True), ("direction_shift", sf, True)),
        refused=False,
        peak=peak,
        corners=corners,
    )
    assert got == verdict
    assert any(says in r for r in reasons), reasons


def test_a_corner_needs_the_radius_of_the_load_that_is_worst_for_it() -> None:
    def at(stress: float, size: float = 0.5) -> tuple[SharpCorner, ...]:
        return (SharpCorner(("a", "b"), 270.0, stress, size, (0.0, 0.0, 0.0)),)

    (alone,) = corner_needs({"nominal": at(100.0)}, REQ)
    # The allowed stress is 200 / 2 = 100 MPa: the radius is that of the elements, about.
    assert alone.radius_mm == pytest.approx(1.25 * 0.75 * 0.5)
    (turned,) = corner_needs({"nominal": at(100.0), "direction_shift": at(150.0)}, REQ)
    over = REQ.held_out_margin * 1.5
    assert turned.radius_mm / alone.radius_mm == pytest.approx(
        over ** (1.0 / corner_exponent(270.0))
    )
    # The same corner on elements half as large shows 1.37 times the stress.
    (finer,) = corner_needs(
        {"nominal": at(100.0), "overload": at(137.1, size=0.25)}, REQ
    )
    assert finer.stress_mpa["overload"] == pytest.approx(100.0, rel=1e-3)
    assert corner_needs({}, REQ) == ()


# ---- the part check, with real solves ----------------------------------------------------


def test_a_part_too_large_to_mesh_finer_does_not_pass(ell: CanonicalMesh3D) -> None:
    def check(**kw: Any) -> dict[str, Any]:
        return run_part_check(
            ell,
            dirichlet_bcs=HELD,
            traction_bcs=PULLED,
            youngs_modulus_mpa=210_000.0,
            poisson_ratio=0.3,
            requirement=PartRequirement(
                allowable_von_mises_mpa=600.0, corner_radius_mm=5.0
            ),
            held_out=False,
            energy_bound=False,
            max_nodes=len(ell.nodes) + 1,
            **kw,
        ).document

    doc = check()
    assert doc["peak_stress"]["status"] == "NOT_CHECKED"
    assert doc["scenarios"][0]["safety_factor"] > 2.0
    assert doc["verdict"] == "UNPROVEN"
    assert f"{len(ell.nodes) + 1} are allowed" in doc["reasons"][-1]
    # Who does not want the peak followed gets the margin of this mesh, and reads so.
    asked = check(peak_check="never")
    assert asked["verdict"] == "PASS"
    assert "this mesh only" in asked["reasons"][-1]


def test_a_higher_limit_for_the_mesh_reaches_every_gate(
    ell: CanonicalMesh3D, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed: list[int] = []
    audit = circuit_breaker.audit_mesh_3d_pathology

    def noted(*args: Any, budget: HarnessBudget, **kw: Any) -> Any:
        allowed.append(budget.max_dofs)
        return audit(*args, budget=budget, **kw)

    def one_solve(count: int) -> None:
        if len(allowed) > 1:
            raise ValueError("no more solves")

    monkeypatch.setattr(circuit_breaker, "audit_mesh_3d_pathology", noted)
    for max_nodes, dofs in ((60_000, 180_000), (40_000, 150_000)):
        allowed.clear()
        report = run_part_check(
            ell,
            dirichlet_bcs=HELD,
            traction_bcs=PULLED,
            youngs_modulus_mpa=210_000.0,
            poisson_ratio=0.3,
            requirement=PartRequirement(allowable_von_mises_mpa=600.0),
            held_out=False,
            energy_bound=False,
            max_nodes=max_nodes,
            charge=one_solve,
        )
        assert report.document["peak_stress"]["stopped"] == "no more solves"
        assert allowed == [dofs, dofs]


def test_the_check_says_which_radius_a_sharp_corner_needs(ell: CanonicalMesh3D) -> None:
    def check(**requirement: float) -> dict[str, Any]:
        report = run_part_check(
            ell,
            dirichlet_bcs=HELD,
            traction_bcs=PULLED,
            youngs_modulus_mpa=210_000.0,
            poisson_ratio=0.3,
            requirement=PartRequirement(**requirement),  # type: ignore[arg-type]
            charge=spent.append,
            max_nodes=12_000,
            held_out="held_out_margin" in requirement,
        )
        assert report.nominal_result is not None
        # The interval of the certificate belongs to the solve on the mesh of the part.
        assert report.document["tier1_25"]["solved_energy_mj"] == pytest.approx(
            report.nominal_result.total_strain_energy_n_mm
        )
        return report.document

    spent: list[int] = []
    doc = check(allowable_von_mises_mpa=60.0, held_out_margin=0.95)
    assert doc["verdict"] == "UNPROVEN"
    assert spent[0] == 3
    assert doc["fem_solves_executed"] == sum(spent) >= 5
    (corner,) = doc["sharp_corners"]
    assert set(corner["faces"]) == {"inner-up", "inner-out"}
    assert corner["angle_deg"] == pytest.approx(270.0, abs=0.5)
    assert set(corner["stress_mpa"]) == {"nominal", "overload", "direction_shift"}
    assert 0.2 < corner["radius_mm"] < 2.0
    # No sensitivities: what helps is a radius, which moving a face does not give.
    assert doc["sensitivities"] is None
    assert any("without a radius" in r for r in doc["reasons"])
    assert any(
        "without a radius" in t for t in doc["credibility_passport"]["limitations"]
    )
    study = doc["peak_stress"]
    nominal = next(s for s in doc["scenarios"] if s["name"] == "nominal")
    assert nominal["stress_for_sf_mpa"] == pytest.approx(
        study["on_meshes"][-1]["stress_mpa"]
    )
    # The real part has that radius, or the load is light: both pass, and say why.
    stated = check(allowable_von_mises_mpa=60.0, corner_radius_mm=2.0)
    light = check(allowable_von_mises_mpa=600.0)
    for passed in (stated, light):
        assert passed["verdict"] == "PASS", passed["reasons"]
        assert any("sharp inner corners carry the load" in r for r in passed["reasons"])


def test_every_mesh_of_the_study_carries_the_force_of_the_brief(
    ell: CanonicalMesh3D,
) -> None:
    forces: list[tuple[int, float]] = []

    class Weighed(TorchFemBackend3D):
        def solve(self, request, **kw):  # type: ignore[no-untyped-def]
            result = super().solve(request, **kw)
            forces.append((len(request.mesh.nodes), result.reactions_n["clamp"][2]))
            return result

    # The tip has a little less area on every new mesh, as a round face may have more.
    def narrower(spots):  # type: ignore[no-untyped-def]
        fine = cut_finer(ell, max_nodes=8_000)(spots)
        nodes = np.asarray(fine.nodes) * np.asarray((1.0, 0.98, 1.0))
        return replace(fine, nodes=tuple(map(tuple, nodes.tolist())))

    run_part_check(
        ell,
        dirichlet_bcs=HELD,
        traction_bcs=PULLED,
        youngs_modulus_mpa=210_000.0,
        poisson_ratio=0.3,
        requirement=PartRequirement(allowable_von_mises_mpa=1000.0),
        backend=Weighed(),
        finer=narrower,
        max_nodes=8_000,
    )
    assert len({nodes for nodes, _ in forces}) >= 2
    *nominal, overload, turned = (abs(f) for _, f in forces)
    assert nominal == pytest.approx([THICK * THICK] * len(nominal), rel=1e-3)
    assert overload == pytest.approx(1.1 * nominal[0], rel=1e-3)
    assert turned == pytest.approx(math.cos(math.radians(10)) * nominal[0], rel=1e-3)


# ---- from the CAD file -------------------------------------------------------------------


def test_a_hole_in_a_plate_gets_to_the_value_of_the_handbook(tmp_path: Path) -> None:
    gmsh = pytest.importorskip("gmsh")
    del gmsh
    from piginot.cad.importing_3d import import_cad_3d

    width, height, thick, radius = 40.0, 60.0, 4.0, 5.0
    step = _plate_with_hole(tmp_path, width, height, thick, radius)
    own = import_cad_3d(step, mesh_size_mm=5.0).mesh
    nodes = np.asarray(own.nodes)
    tri = np.asarray(own.surface_triangles)
    ends = {}
    for name, ids in own.semantic_face_tags.items():
        z = nodes[tri[list(ids)]][:, :, 2]
        if np.ptp(z) < 1e-9 and abs(float(z.flat[0])) in (0.0, height):
            ends[float(z.flat[0])] = name
    report = run_part_check(
        own,
        dirichlet_bcs=(
            DirichletBC3D("clamp", (ends[0.0],), ("x", "y", "z"), (0.0,) * 3),
        ),
        traction_bcs=(TractionBC3D("pull", (ends[height],), (0.0, 0.0, 10.0)),),
        youngs_modulus_mpa=210_000.0,
        poisson_ratio=0.3,
        requirement=PartRequirement(allowable_von_mises_mpa=100.0),
        finer=finer_from_step(step, own, mesh_size_mm=5.0),
        held_out=False,
    )
    study = report.document["peak_stress"]
    assert (study["status"], study["meshed_from"]) == ("HOLDS", "cad_file")
    # Peterson, chart 4.1: a hole of d/w = 0.25 under tension, on the net section.
    share = 2.0 * radius / width
    net = 3.0 - 3.14 * share + 3.667 * share**2 - 1.527 * share**3
    handbook = net * 10.0 / (1.0 - share)
    last = study["on_meshes"][-1]
    assert last["stress_mpa"] == pytest.approx(handbook, rel=0.05)
    first = study["on_meshes"][0]
    assert abs(last["stress_mpa"] / handbook - 1) < abs(
        first["stress_mpa"] / handbook - 1
    )
    assert last["nodes"] < 20_000


def _plate_with_hole(
    folder: Path, width: float, height: float, thick: float, radius: float
) -> Path:
    import gmsh

    path = folder / "plate.step"
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        plate = gmsh.model.occ.addBox(-width / 2, 0, 0, width, thick, height)
        hole = gmsh.model.occ.addCylinder(0, -1, height / 2, 0, thick + 2, 0, radius)
        gmsh.model.occ.cut([(3, plate)], [(3, hole)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def test_a_file_of_another_part_is_not_used(tmp_path: Path) -> None:
    pytest.importorskip("gmsh")
    step = _plate_with_hole(tmp_path, 40.0, 60.0, 4.0, 5.0)
    brick = make_brick_tet4_mesh(lx=24.0, ly=10.0, lz=8.0, nx=4, ny=2, nz=2)
    assert finer_from_step(step, brick) is None
    broken = tmp_path / "broken.step"
    broken.write_text("not a STEP file", encoding="utf-8")
    assert finer_from_step(broken, brick) is None
    assert same_part(brick, brick)


def test_the_size_asked_for_reaches_only_the_place_it_was_asked_for(
    tmp_path: Path,
) -> None:
    pytest.importorskip("gmsh")
    from piginot.cad.importing_3d import import_cad_3d

    step = _plate_with_hole(tmp_path, 40.0, 60.0, 4.0, 5.0)
    spot = (5.0, 0.0, 30.0)
    own = import_cad_3d(step, mesh_size_mm=5.0).mesh
    fine = import_cad_3d(step, mesh_size_mm=5.0, finer_at=((*spot, 0.4),)).mesh
    assert set(fine.semantic_face_tags) == set(own.semantic_face_tags)

    def size(mesh: CanonicalMesh3D, at: tuple[float, float, float]) -> float:
        centres, sizes = longest_edges(mesh)
        return float(sizes[np.argmin(np.linalg.norm(centres - np.asarray(at), axis=1))])

    assert size(fine, spot) < 1.0
    assert size(fine, (-15.0, 2.0, 5.0)) > 2.0
    for bad in ((*spot, 0.0), (math.nan, 0.0, 0.0, 1.0)):
        with pytest.raises(ValueError):
            import_cad_3d(step, mesh_size_mm=5.0, finer_at=(bad,))
