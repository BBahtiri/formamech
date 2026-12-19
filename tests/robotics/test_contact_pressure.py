"""The contact force and pressure pre-check: inputs, mesh, collision model, FEM and STEP."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.robotics import contact_pressure as cp
from piginot.robotics.robot_import import load_builtin_robot, parse_urdf
from piginot.robotics.robot_runs import effective_mass_report

HAND = cp.BodyRegionLimit(
    name="hand",
    max_force_n=140.0,
    max_pressure_n_per_cm2=200.0,
    transient_factor=2.0,
    effective_mass_kg=0.6,
    spring_constant_n_per_mm=75.0,
    layer_youngs_modulus_mpa=2.0,
    layer_thickness_mm=2.0,
    source="test values, not from a standard",
)
SMALL = cp.ToolFace(4.0, 3.0, 0.6)


def _curve(
    label: str = "face",
    depths: tuple[float, ...] = (0.4, 0.8, 1.2),
    forces: tuple[float, ...] = (4.0, 12.0, 30.0),
    pressures: tuple[float, ...] = (40.0, 80.0, 150.0),
) -> cp.ContactCurve:
    return cp.ContactCurve(
        label=label,
        depths_mm=depths,
        forces_n=forces,
        peak_pressures_n_per_cm2=pressures,
        contact_areas_mm2=tuple(10.0 * d for d in depths),
    )


# --- inputs -------------------------------------------------------------------------------------


def test_a_body_region_needs_its_layer_and_the_source_of_its_limits() -> None:
    doc = HAND.document()
    assert cp.BodyRegionLimit.from_mapping(doc) == HAND
    with pytest.raises(ValueError, match="source"):
        cp.BodyRegionLimit.from_mapping({**doc, "source": " "})
    with pytest.raises(ValueError, match="lacks layer_thickness_mm"):
        cp.BodyRegionLimit.from_mapping(
            {k: v for k, v in doc.items() if k != "layer_thickness_mm"}
        )
    with pytest.raises(ValueError, match="transient_factor"):
        cp.BodyRegionLimit.from_mapping({**doc, "transient_factor": 0.5})
    with pytest.raises(ValueError, match="layer_youngs_modulus_mpa"):
        cp.BodyRegionLimit.from_mapping({**doc, "layer_youngs_modulus_mpa": 0.0})


def test_a_collision_a_pad_and_a_face_refuse_nonsense() -> None:
    with pytest.raises(ValueError, match="effective mass"):
        cp.Collision(robot_mass_kg=0.0, speed_mm_s=100.0)
    with pytest.raises(ValueError, match="speed"):
        cp.Collision(robot_mass_kg=1.0, speed_mm_s=math.nan)
    with pytest.raises(ValueError, match="clamping"):
        cp.Collision(robot_mass_kg=1.0, speed_mm_s=100.0, clamp_force_n=-1.0)
    with pytest.raises(ValueError, match="thickness"):
        cp.Pad(1.0, 0.0)
    with pytest.raises(ValueError, match="edge_radius_mm"):
        cp.ToolFace(4.0, 3.0, 2.0)
    with pytest.raises(ValueError, match="edge_radius_mm"):
        cp.ToolFace(4.0, 3.0, 0.05)
    assert cp.ToolFace(4.0, 3.0, 1.0, ("x", "z")).zone_labels() == {
        "face": "face",
        "edges_a": "edges at x_min and x_max",
        "edges_b": "edges at z_min and z_max",
        "corners": "corners",
    }


# --- geometry -----------------------------------------------------------------------------------


def test_the_contact_face_is_read_as_an_axis_aligned_plane() -> None:
    mesh = make_brick_tet10_mesh(20.0, 10.0, 6.0, 4, 2, 2)
    top = cp.face_frame(mesh, "z_max")
    assert (top.normal_axis, top.sign, top.in_plane) == (2, 1, (0, 1))
    assert top.plane_mm == pytest.approx(6.0)
    assert top.upper_mm == pytest.approx((20.0, 10.0))
    side = cp.face_frame(mesh, "y_max")
    assert (side.normal_axis, side.sign, side.in_plane) == (1, 1, (0, 2))
    with pytest.raises(LookupError, match="no face"):
        cp.face_frame(mesh, "lid")
    c, s = math.cos(0.5), math.sin(0.5)
    tilted = type(mesh)(
        nodes=tuple((c * x - s * z, y, s * x + c * z) for x, y, z in mesh.nodes),
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
    )
    with pytest.raises(ValueError, match="coordinate plane"):
        cp.face_frame(tilted, "z_max")


def test_nodal_areas_add_up_to_the_face_area() -> None:
    mesh = make_brick_tet10_mesh(20.0, 10.0, 6.0, 4, 2, 2)
    areas = cp.nodal_areas(mesh, ["z_max"])
    assert sum(areas.values()) == pytest.approx(200.0, rel=1e-12)
    assert len(areas) == (2 * 4 + 1) * (2 * 2 + 1)


def test_the_stack_is_a_quarter_meshed_finely_at_the_tool_edge() -> None:
    pad = cp.Pad(1.0, 1.0)
    stack = cp.contact_stack(SMALL, HAND, pad)
    nodes = np.asarray(stack.mesh.nodes)
    assert nodes.min(axis=0) == pytest.approx((0.0, 0.0, 0.0))
    assert nodes[:, 2].max() == pytest.approx(3.0) == stack.top_mm
    # The tool's edges and the pad's underside are element boundaries.
    for value, axis in ((2.0, 0), (1.5, 1), (2.0, 2)):
        assert np.isclose(nodes[:, axis], value).any()
    xs = np.unique(
        np.round(nodes[np.isclose(nodes[:, 1], 0) & np.isclose(nodes[:, 2], 0), 0], 9)
    )
    step = np.diff(xs)
    assert step[np.searchsorted(xs, 2.0) - 1] < step[0]
    ids = np.asarray(stack.cell_material_ids)
    mids = nodes[np.asarray(stack.mesh.cells)[:, :4]].mean(axis=1)
    assert set(ids[mids[:, 2] < 2.0]) == {0}
    over = (mids[:, 2] > 2.0) & (mids[:, 0] < 2.0) & (mids[:, 1] < 1.5)
    assert set(ids[over]) == {1}
    assert set(ids[(mids[:, 2] > 2.0) & ~over]) == {2}
    assert set(cp.contact_stack(SMALL, HAND).cell_material_ids) == {0}


def test_the_pad_step_has_the_volume_of_the_rounded_block(tmp_path: Path) -> None:
    pytest.importorskip("build123d")
    out = tmp_path / "pad.step"
    width, length, t, r = 20.0, 10.0, 5.0, 2.0
    info = cp.write_pad_step(out, width, length, t, r)
    assert info["written"] and out.is_file()
    edge = (1.0 - math.pi / 4.0) * r * r
    corner = r**3 * (1.0 - math.pi / 6.0)
    top_edges = 2.0 * ((width - 2 * r) + (length - 2 * r))
    upright_edges = 4.0 * (t - r)
    expected = width * length * t - edge * (top_edges + upright_edges) - 4.0 * corner
    assert info["volume_mm3"] == pytest.approx(expected, rel=1e-6)


def test_design_candidates_go_from_least_to_most_change() -> None:
    cands = cp.design_candidates(
        cp.ToolFace(10.0, 6.0, 0.5),
        edge_radii_mm=(2.0, 0.5, 1.0, 9.0),
        moduli_mpa=(1.0, 5.0),
        thicknesses_mm=(8.0, 3.0),
    )
    assert cands == [
        (1.0, None),
        (2.0, None),
        (2.0, cp.Pad(5.0, 3.0)),
        (2.0, cp.Pad(1.0, 3.0)),
        (2.0, cp.Pad(5.0, 8.0)),
        (2.0, cp.Pad(1.0, 8.0)),
    ]


# --- collision model ----------------------------------------------------------------------------


def test_the_reduced_mass_is_the_two_body_one() -> None:
    assert cp.reduced_mass_kg(5.0, 0.6) == pytest.approx(5.0 * 0.6 / 5.6)


def test_the_peak_force_balances_the_collision_energy() -> None:
    row = cp.assess(_curve(), HAND, cp.Collision(robot_mass_kg=5.0, speed_mm_s=150.0))
    t = row["transient"]
    mu = cp.reduced_mass_kg(5.0, 0.6)
    assert t["energy_mj"] == pytest.approx(0.5 * mu * 0.15**2 * 1000.0)
    f = t["peak_force_n"]
    d = np.interp(f, (0.0, 4.0, 12.0, 30.0), (0.0, 0.4, 0.8, 1.2))
    fd = [(0.0, 0.0), (0.4, 4.0), (0.8, 12.0)]
    layer = sum(
        0.5 * (a[1] + b[1]) * (b[0] - a[0]) for a, b in zip(fd, fd[1:], strict=False)
    )
    layer += 0.5 * (12.0 + f) * (d - 0.8)
    assert layer + f * f / (2.0 * 75.0) == pytest.approx(t["energy_mj"], rel=1e-9)
    assert t["verdict"] == "pass" and not t["extrapolated"]
    assert t["peak_pressure_n_per_cm2"] == pytest.approx(
        np.interp(f, (0, 4, 12, 30), (0, 40, 80, 150))
    )


def test_the_highest_safe_speed_reaches_the_first_limit() -> None:
    tight = cp.BodyRegionLimit.from_mapping(
        {**HAND.document(), "max_pressure_n_per_cm2": 50.0, "transient_factor": 1.0}
    )
    row = cp.assess(_curve(), tight, cp.Collision(5.0, 100.0))
    assert row["limited_by"] == "pressure"
    at_limit = cp.assess(_curve(), tight, cp.Collision(5.0, row["max_speed_mm_s"]))
    assert at_limit["transient"]["peak_pressure_n_per_cm2"] == pytest.approx(
        50.0, rel=1e-6
    )
    faster = cp.assess(_curve(), tight, cp.Collision(5.0, 1.2 * row["max_speed_mm_s"]))
    assert faster["transient"]["verdict"] == "fail"


def test_beyond_the_solved_range_is_said_not_guessed() -> None:
    fast = cp.assess(
        _curve(), HAND, cp.Collision(robot_mass_kg=20.0, speed_mm_s=1500.0)
    )
    assert fast["transient"]["extrapolated"]
    assert fast["transient"]["verdict"] in ("beyond_solved_range", "fail")
    assert fast["max_speed_is_lower_bound"]
    clamp = cp.assess(_curve(), HAND, cp.Collision(5.0, 100.0, clamp_force_n=60.0))
    assert clamp["quasi_static"]["extrapolated"]
    assert clamp["quasi_static"]["verdict"] in ("beyond_solved_range", "fail")
    hard = cp.assess(_curve(), HAND, cp.Collision(5.0, 100.0, clamp_force_n=150.0))
    assert hard["quasi_static"]["verdict"] == "fail"


def test_a_curve_whose_force_does_not_grow_is_refused() -> None:
    with pytest.raises(ValueError, match="does not grow"):
        cp.assess(_curve(forces=(4.0, 3.0, 5.0)), HAND, cp.Collision(5.0, 100.0))


def test_the_summary_names_the_failing_zone_and_the_slowest_speed() -> None:
    col = cp.Collision(5.0, 150.0, clamp_force_n=25.0)
    hand = cp.BodyRegionLimit.from_mapping({**HAND.document(), "transient_factor": 1.0})
    corners = _curve("corners", pressures=(80.0, 160.0, 260.0))
    rows = [cp.assess(_curve(), hand, col), cp.assess(corners, hand, col)]
    summary = cp.summarise(rows, [hand])
    assert summary["hand"]["worst_position"] == "corners"
    assert summary["hand"]["failing_positions"] == ["corners"]
    assert summary["hand"]["max_speed_position"] == "corners"
    assert cp.overall_verdict(summary) == "fail"


# --- FEM ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bare() -> list[cp.ContactCurve]:
    return cp.contact_curve(SMALL, HAND, depth_mm=0.3, load_steps=3)


@pytest.fixture(scope="module")
def padded() -> list[cp.ContactCurve]:
    return cp.contact_curve(
        SMALL, HAND, pad=cp.Pad(1.0, 1.0), depth_mm=0.3, load_steps=3
    )


def test_one_solve_gives_a_force_curve_and_a_pressure_curve_per_zone(
    bare: list[cp.ContactCurve],
) -> None:
    assert [c.label for c in bare] == list(SMALL.zone_labels().values())
    forces = bare[0].forces_n
    assert len(forces) == 3 and all(c.forces_n == forces for c in bare)
    assert all(b > a > 0.0 for a, b in zip(forces, forces[1:], strict=False))
    assert bare[0].depths_mm[-1] == pytest.approx(0.3, rel=1e-9)
    for c in bare:
        assert all(
            b > a
            for a, b in zip(
                c.peak_pressures_n_per_cm2, c.peak_pressures_n_per_cm2[1:], strict=False
            )
        )
    # The contact covers no more than the face (4 x 3 mm), and the peak is at least the mean.
    for f, a, p in zip(
        forces, bare[0].contact_areas_mm2, bare[3].peak_pressures_n_per_cm2, strict=True
    ):
        assert 0.0 < a <= 12.0 + 1e-9
        assert p >= 100.0 * f / a


def test_a_bare_rigid_face_presses_hardest_at_its_corners_and_edges(
    bare: list[cp.ContactCurve],
) -> None:
    face, edges_a, edges_b, corners = (c.peak_pressures_n_per_cm2[-1] for c in bare)
    assert corners > max(edges_a, edges_b) > face
    # Two symmetric pairs of edges on a near-square face press alike.
    assert edges_a == pytest.approx(edges_b, rel=0.1)


def test_a_pad_spreads_the_load_and_takes_the_peak_off_the_corners(
    bare: list[cp.ContactCurve], padded: list[cp.ContactCurve]
) -> None:
    # Compare at the same force, read off each curve.
    force = min(bare[0].forces_n[-1], padded[0].forces_n[-1])

    def at(c: cp.ContactCurve) -> float:
        return float(
            np.interp(force, (0.0, *c.forces_n), (0.0, *c.peak_pressures_n_per_cm2))
        )

    assert at(padded[3]) < 0.5 * at(bare[3])
    assert max(at(c) for c in padded) < max(at(c) for c in bare)
    # The pad stops at the tool's footprint: the body is loaded over about the face, not more.
    assert padded[0].contact_areas_mm2[-1] <= 1.2 * 12.0


def test_the_check_reports_every_zone_for_every_region(
    bare: list[cp.ContactCurve],
) -> None:
    result = cp.check_contact(
        SMALL, [HAND], cp.Collision(2.0, 100.0), depth_fraction=0.15
    )
    assert result["fem_solves"] >= 1
    assert {r["position"] for r in result["rows"]} == set(SMALL.zone_labels().values())
    assert result["summary"]["hand"]["verdict"] in ("pass", "fail", "unresolved")
    assert result["tool"] == {
        "size_mm": [4.0, 3.0],
        "axes": ["x", "y"],
        "edge_radius_mm": 0.6,
        "pad": None,
    }


def test_no_solve_starts_once_the_call_s_time_is_spent() -> None:
    charged: list[int] = []
    curves = cp.contact_curve(
        SMALL,
        HAND,
        depth_mm=0.3,
        before_solve=lambda: charged.append(1),
        deadline=time.perf_counter() - 1.0,
    )
    assert charged == []  # nothing solved, nothing charged
    assert all(c.out_of_time and not c.depths_mm and c.solves == 0 for c in curves)
    assert "time" in curves[0].failure_reason
    # A solve expected to take longer than what is left does not start either.
    late = cp.contact_curve(
        SMALL, HAND, depth_mm=0.3, deadline=time.perf_counter() + 5.0, expected_s=60.0
    )
    assert late[0].out_of_time and late[0].solves == 0
    result = cp.check_contact(
        SMALL, [HAND], cp.Collision(2.0, 100.0), deadline=time.perf_counter() - 1.0
    )
    assert result["verdict"] == "unresolved" and result["out_of_time"]
    assert result["unsolved"][0]["out_of_time"] and result["fem_solves"] == 0


def test_a_solve_past_the_deadline_keeps_the_steps_it_solved() -> None:
    # The solve starts before the deadline, which passes before its first load step ends
    # (the charge for the solve waits it out): it stops after that step.
    curves = cp.contact_curve(
        SMALL,
        HAND,
        depth_mm=0.3,
        load_steps=3,
        before_solve=lambda: time.sleep(1.0),
        deadline=time.perf_counter() + 0.8,
    )
    assert curves[0].out_of_time and curves[0].solves == 1
    assert len(curves[0].depths_mm) == 1
    assert curves[0].depths_mm[0] == pytest.approx(0.3 / 3 - 0.02 * 2 / 3, rel=1e-9)
    assert curves[0].failed_depth_mm == 0.3 and "time limit" in curves[0].failure_reason


def test_a_redesign_out_of_time_lists_what_it_did_not_try_and_goes_on_later() -> None:
    collision = cp.Collision(2.0, 100.0)
    stopped = cp.redesign(
        SMALL,
        [HAND],
        collision,
        edge_radii_mm=(1.0,),
        moduli_mpa=(),
        thicknesses_mm=(),
        deadline=time.perf_counter() - 1.0,
    )
    assert stopped["out_of_time"] and stopped["candidates_tried"] == []
    assert stopped["not_tried"] == [{"edge_radius_mm": 1.0, "pad": None}]
    assert stopped["fem_solves"] == 0
    # An earlier run's finished entries are taken over without solving them again.
    earlier = {
        "edge_radius_mm": 1.0,
        "pad": None,
        "regions_checked": ["hand"],
        "rows": [],
        "unsolved": [],
        "fem_solves": 1,
        "out_of_time": False,
        "passes": False,
        "summary": {},
    }
    goes_on = cp.redesign(
        SMALL,
        [HAND],
        collision,
        edge_radii_mm=(1.0,),
        moduli_mpa=(),
        thicknesses_mm=(),
        deadline=time.perf_counter() - 1.0,
        previous=[earlier],
    )
    (kept,) = goes_on["candidates_tried"]
    assert kept["from_earlier_run"] and kept["fem_solves"] == 0
    assert goes_on["not_tried"] == [] and not goes_on["out_of_time"]
    assert not goes_on["found"]
    # An entry that was cut short is solved again, not taken over.
    cut = cp.redesign(
        SMALL,
        [HAND],
        collision,
        edge_radii_mm=(1.0,),
        moduli_mpa=(),
        thicknesses_mm=(),
        deadline=time.perf_counter() - 1.0,
        previous=[{**earlier, "out_of_time": True}],
    )
    assert cut["candidates_tried"] == [] and cut["out_of_time"]


# --- robot --------------------------------------------------------------------------------------

_SLIDER = b"""<robot name="slider">
  <link name="base"/>
  <link name="carriage"><inertial><mass value="3.0"/><origin xyz="0 0 0"/>
    <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="slide" type="prismatic"><parent link="base"/><child link="carriage"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="100" velocity="1"/></joint>
</robot>"""


def test_a_slider_feels_like_its_whole_mass_along_its_axis() -> None:
    model = parse_urdf(_SLIDER)
    along = effective_mass_report(
        model, joint_positions=[0.0], direction=(2.0, 0.0, 0.0)
    )
    assert along["effective_mass_kg"] == pytest.approx(3.0, rel=1e-12)
    assert along["direction"] == [1.0, 0.0, 0.0]
    slanted = effective_mass_report(
        model, joint_positions=[0.0], direction=(1.0, 1.0, 0.0)
    )
    assert slanted["effective_mass_kg"] == pytest.approx(6.0, rel=1e-12)
    loaded = effective_mass_report(
        model, joint_positions=[0.0], direction=(1.0, 0.0, 0.0), payload_kg=1.5
    )
    assert loaded["effective_mass_kg"] == pytest.approx(4.5, rel=1e-12)
    with pytest.raises(ValueError, match="cannot move"):
        effective_mass_report(model, joint_positions=[0.0], direction=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="direction"):
        effective_mass_report(model, joint_positions=[0.0], direction=(0.0, 0.0, 0.0))


def test_the_demo_arm_has_an_effective_mass_that_grows_with_payload() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    pose = [0.0, 45.0, -100.0, 0.0, -35.0, 0.0]
    bare = effective_mass_report(
        model, joint_positions=pose, direction=(0.0, 0.0, -1.0)
    )
    heavy = effective_mass_report(
        model, joint_positions=pose, direction=(0.0, 0.0, -1.0), payload_kg=2.0
    )
    # A point mass m at the tool adds m I to the tool's operational-space inertia, so the mass
    # felt along any direction grows by at least m (more where the arm is redundant).
    assert heavy["effective_mass_kg"] >= bare["effective_mass_kg"] + 2.0 - 1e-9
    assert bare["effective_mass_kg"] > 0.0
