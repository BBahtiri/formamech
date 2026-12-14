"""Pressing a tool onto the user's own meshed part: scene builder and contact mask."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.robotics.newton_scenarios import (
    build_part_push_scenario,
    build_push_scenario,
    part_arrays_from_mesh,
    part_contact_damping_n_s_per_mm,
)
from piginot.robotics.newton_warp_bridge import (
    BatchedNewtonWarpCoupler,
    newton_substeps_per_step,
    run_batched_newton_rollout,
)
from tests.part_mesh_helpers import box_part_mesh


def _box() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return part_arrays_from_mesh(box_part_mesh())  # 5 x 4 x 4 nodes, 3 mm apart


def test_a_quadratic_mesh_is_reduced_to_its_corner_nodes_and_renumbered() -> None:
    nodes4, tets4, tris4 = part_arrays_from_mesh(box_part_mesh())
    nodes10, tets10, tris10 = part_arrays_from_mesh(box_part_mesh(tet10=True))
    np.testing.assert_array_equal(nodes10, nodes4)
    np.testing.assert_array_equal(tets10, tets4)
    np.testing.assert_array_equal(tris10, tris4)
    assert nodes10.shape == (80, 3) and tets10.shape == (216, 4)


@pytest.mark.parametrize(("unit", "factor"), [("cm", 10.0), ("m", 1000.0)])
def test_a_mesh_in_another_length_unit_is_converted_to_millimetres(
    unit: str, factor: float
) -> None:
    nodes_mm, _, _ = part_arrays_from_mesh(box_part_mesh())
    nodes, _, _ = part_arrays_from_mesh(box_part_mesh(unit=unit))
    np.testing.assert_allclose(nodes, nodes_mm)
    assert box_part_mesh(unit=unit).nodes[-1][2] * factor == pytest.approx(9.0)


def test_a_hexahedral_mesh_is_refused_with_a_way_forward() -> None:
    cube = tuple(
        (float(i), float(j), float(k)) for k in (0, 1) for j in (0, 1) for i in (0, 1)
    )
    hexa = CanonicalMesh3D(
        nodes=cube,
        cells=((0, 1, 3, 2, 4, 5, 7, 6),),
        cell_type=CellType3D.HEX8,
        surface_triangles=((0, 2, 1),),
        semantic_face_tags={},
    )
    with pytest.raises(ValueError, match="hexahedra.*Geometry page"):
        part_arrays_from_mesh(hexa)


def test_the_bottom_is_clamped_and_only_the_top_surface_takes_contact() -> None:
    nodes, tets, tris = _box()
    sc = build_part_push_scenario(nodes, tets, tris, batch_size=3, steps=20)
    # 10 % of the 9 mm height: only the bottom layer of nodes.
    assert sc.support_z_mm == pytest.approx(0.9)
    assert len(sc.fixed_nodes) == 20
    assert all(nodes[i, 2] == 0.0 for i in sc.fixed_nodes)
    # The tool lands on the top face; the walls, the inside and the underside never load.
    assert sc.contact_nodes is not None
    assert sc.contact_nodes.size == 20
    assert np.all(nodes[sc.contact_nodes, 2] == 9.0)
    assert sc.top_z_mm == pytest.approx(9.0)
    # Surface element length and the lengths that follow from it.
    assert sc.edge_length_mm == pytest.approx(3.0)
    assert sc.contact_radius_mm == pytest.approx(6.0)
    np.testing.assert_allclose(sc.push_depths_mm, [0.375, 0.75, 1.125])


def test_the_tool_comes_down_over_the_top_surface_on_a_smooth_path() -> None:
    nodes, tets, tris = _box()
    sc = build_part_push_scenario(nodes, tets, tris, batch_size=4, steps=40)
    x, y, z = (sc.tool_traj_mm[:, :, i] for i in range(3))
    assert sc.tool_traj_mm.shape == (41, 4, 3)
    assert sc.contact_point_mm is not None
    assert np.all(x == sc.contact_point_mm[0]) and np.all(y == sc.contact_point_mm[1])
    # Starts one gap above first touch, ends the requested depth below it.
    assert np.all(z[0] == pytest.approx(9.0 + 6.0 + 3.0))
    np.testing.assert_allclose(z[-1], 9.0 + 6.0 - sc.push_depths_mm)
    assert (np.diff(z, axis=0) <= 1e-12).all()


def test_the_contact_point_can_be_chosen_and_must_be_over_the_part() -> None:
    nodes, tets, tris = _box()
    sc = build_part_push_scenario(nodes, tets, tris, contact_xy_mm=(6.0, 4.5))
    assert sc.contact_point_mm == (6.0, 4.5, 9.0)
    with pytest.raises(ValueError, match="not over the part"):
        build_part_push_scenario(nodes, tets, tris, contact_xy_mm=(60.0, 0.0))
    with pytest.raises(ValueError, match="two finite numbers"):
        build_part_push_scenario(nodes, tets, tris, contact_xy_mm=(1.0,))


def test_inward_facing_surface_triangles_give_the_same_scene() -> None:
    nodes, tets, tris = _box()
    outward = build_part_push_scenario(nodes, tets, tris, batch_size=2, steps=10)
    inward = build_part_push_scenario(
        nodes, tets, tris[:, (0, 2, 1)], batch_size=2, steps=10
    )
    assert inward.contact_nodes is not None and outward.contact_nodes is not None
    np.testing.assert_array_equal(inward.contact_nodes, outward.contact_nodes)
    np.testing.assert_array_equal(inward.tool_traj_mm, outward.tool_traj_mm)


def test_a_slope_picks_the_highest_point_near_the_contact() -> None:
    nodes, tets, tris = _box()
    ramp = nodes.copy()
    ramp[:, 2] = ramp[:, 2] + 0.1 * ramp[:, 0] * (
        ramp[:, 2] > 8.0
    )  # tilt the top face only
    sc = build_part_push_scenario(ramp, tets, tris, contact_xy_mm=(0.0, 0.0))
    near = np.linalg.norm(ramp[:, :2], axis=1) <= 3.0
    top = near & (ramp[:, 2] > 8.0)
    assert sc.top_z_mm == pytest.approx(float(ramp[top, 2].max()))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"push_depth_mm": 3.0}, "must stay below the surface element length"),
        ({"push_depth_mm": 2.0, "depth_spread": 0.5}, "at most 2 mm"),
        ({"push_depth_mm": -1.0}, "positive"),
        ({"contact_radius_mm": 0.0}, "positive"),
        ({"start_gap_mm": -1.0}, "non-negative"),
        ({"depth_spread": 1.0}, "depth_spread"),
        ({"batch_size": 0}, "at least 1"),
        ({"support_height_fraction": 0.0}, "support_height_fraction"),
        ({"support_height_fraction": 0.9}, "support_height_fraction"),
    ],
)
def test_nonsense_part_scenes_are_refused_with_a_reason(
    kwargs: dict[str, object], match: str
) -> None:
    nodes, tets, tris = _box()
    with pytest.raises(ValueError, match=match):
        build_part_push_scenario(nodes, tets, tris, **kwargs)  # type: ignore[arg-type]


def test_a_push_that_would_reach_the_clamp_is_refused() -> None:
    # A plate one element thick: the push cannot go deeper than the plate above its clamp.
    nodes, tets, tris = part_arrays_from_mesh(box_part_mesh(5, 5, 2, 3.0))
    with pytest.raises(ValueError, match="reaches the clamped bottom"):
        build_part_push_scenario(
            nodes,
            tets,
            tris,
            push_depth_mm=2.9,
            depth_spread=0.0,
            support_height_fraction=0.5,
        )


def test_a_part_with_no_height_along_z_is_refused() -> None:
    nodes, tets, tris = _box()
    flat = nodes.copy()
    flat[:, 2] = 0.0
    with pytest.raises(ValueError, match="no height along z"):
        build_part_push_scenario(flat, tets, tris)


def test_a_contact_mask_loads_only_the_listed_nodes() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 5.0]])
    from piginot.robotics.live_coupling import ContactGeomState

    geom = ContactGeomState(
        name="tool", position_mm=(0.0, 0.0, 0.0), radius_mm=3.0, stiffness_n_per_mm=1.0
    )
    import torch

    q = torch.tensor([[0.0, 0.0, 1.5]], dtype=torch.float64)
    qd = torch.zeros_like(q)
    free = BatchedNewtonWarpCoupler(nodes)
    _, all_forces = free.step_batched_torch(q, qd, (geom,))
    masked = BatchedNewtonWarpCoupler(nodes, contact_nodes=[0])
    _, some = masked.step_batched_torch(q, qd, (geom,))
    # Nodes 0 and 1 are inside the sphere; the mask keeps only node 0.
    assert float(all_forces[0, 0].abs().sum()) > 0.0
    assert float(all_forces[0, 1].abs().sum()) > 0.0
    assert float(all_forces[0, 2].abs().sum()) == 0.0
    torch.testing.assert_close(some[0, 0], all_forces[0, 0])
    assert float(some[0, 1].abs().sum()) == 0.0


@pytest.mark.parametrize("bad", [[], [-1], [3]])
def test_a_mask_with_no_or_unknown_nodes_is_refused(bad: list[int]) -> None:
    with pytest.raises(ValueError, match="contact_nodes"):
        BatchedNewtonWarpCoupler(np.zeros((3, 3)), contact_nodes=bad)


def test_listing_every_node_changes_nothing_about_a_rollout() -> None:
    sc = build_push_scenario(batch_size=2, steps=12)
    plain = run_batched_newton_rollout(
        sc.nodes_mm, sc.tool_traj_mm, contact_radius_mm=sc.contact_radius_mm
    )
    listed = run_batched_newton_rollout(
        sc.nodes_mm,
        sc.tool_traj_mm,
        contact_radius_mm=sc.contact_radius_mm,
        contact_nodes=np.arange(sc.nodes_mm.shape[0]),
    )
    assert listed.mean_tool_divergence_mm == plain.mean_tool_divergence_mm
    assert listed.mean_object_divergence_mm == plain.mean_object_divergence_mm


def test_the_lattice_scene_is_unchanged_by_the_part_scene() -> None:
    sc = build_push_scenario(batch_size=3, steps=10)
    assert sc.contact_nodes is None and sc.contact_point_mm is None
    assert sc.edge_length_mm is None and sc.support_z_mm is None
    assert sc.tool_traj_mm[:, :, :2].max() == 0.0


def test_the_contact_damping_of_a_part_is_what_one_step_of_its_nodes_can_carry() -> (
    None
):
    # A 3 mm element weighs 27 mg at 1000 kg/m3; half of m / dt is 8.1e-7 N s/mm.
    c = part_contact_damping_n_s_per_mm(3.0, 1.0 / 60.0)
    assert c == pytest.approx(8.1e-7)
    # Finer elements weigh far less, so they carry far less damping (h cubed over dt).
    assert part_contact_damping_n_s_per_mm(1.5, 1.0 / 60.0) == pytest.approx(c / 8.0)
    assert part_contact_damping_n_s_per_mm(3.0, 1.0 / 30.0) == pytest.approx(c / 2.0)
    # The lattice default is thousands of times above it: the reason a part needs its own value.
    assert 0.04 / c > 1.0e4
    for bad in ((0.0, 0.01), (3.0, 0.0)):
        with pytest.raises(ValueError, match="must be positive"):
            part_contact_damping_n_s_per_mm(*bad)


def test_the_substep_count_follows_stiffness_and_the_smallest_element() -> None:
    nodes, tets, _ = _box()
    soft = newton_substeps_per_step(
        nodes, tets, youngs_mpa=0.05, poisson=0.45, dt_s=1.0 / 60.0
    )
    stiff = newton_substeps_per_step(
        nodes, tets, youngs_mpa=5.0, poisson=0.45, dt_s=1.0 / 60.0
    )
    assert soft == 192
    # The wave speed grows with the square root of the stiffness.
    assert stiff / soft == pytest.approx(10.0, rel=0.02)
    with pytest.raises(ValueError, match="poisson"):
        newton_substeps_per_step(nodes, tets, youngs_mpa=1.0, poisson=0.5, dt_s=0.01)


def test_the_substep_estimate_matches_the_plugin_that_does_the_stepping() -> None:
    pytest.importorskip("newton")
    plugin = pytest.importorskip("formamech_newton.object_step")
    nodes, tets, _ = _box()
    for young in (0.05, 0.5):
        step = plugin.NewtonObjectStep(
            nodes, tets, youngs_mpa=young, poisson=0.45, fixed_nodes=[0, 1, 2]
        )
        expected = max(1, int(np.ceil((1.0 / 60.0) / step.stable_dt())))
        assert (
            newton_substeps_per_step(
                nodes, tets, youngs_mpa=young, poisson=0.45, dt_s=1.0 / 60.0
            )
            == expected
        )
