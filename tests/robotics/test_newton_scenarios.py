"""The built-in push scenario behind ``robotics.rollout_newton``."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.robotics.newton_scenarios import build_push_scenario


def _volumes(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p = nodes[tets]
    return np.linalg.det(p[:, 1:] - p[:, :1]) / 6.0


def test_the_lattice_is_a_conforming_positively_oriented_tet_mesh() -> None:
    sc = build_push_scenario(grid_nodes=(4, 3, 3), spacing_mm=2.0, push_depth_mm=0.5)
    vols = _volumes(sc.nodes_mm, sc.tets)
    assert (vols > 0.0).all()
    # The tets fill the block exactly: 3 x 2 x 2 cells of 2 mm.
    assert vols.sum() == pytest.approx(6.0 * 4.0 * 4.0)
    faces: dict[tuple[int, ...], int] = {}
    for tet in sc.tets:
        for drop in range(4):
            key = tuple(sorted(int(v) for k, v in enumerate(tet) if k != drop))
            faces[key] = faces.get(key, 0) + 1
    assert set(faces.values()) <= {1, 2}
    boundary = sum(1 for n in faces.values() if n == 1)
    # Each outer face of the block is split into two triangles per cell face.
    assert boundary == 2 * 2 * (3 * 2 + 3 * 2 + 2 * 2)


def test_the_bottom_layer_is_the_support_and_the_top_is_where_the_tool_lands() -> None:
    sc = build_push_scenario(grid_nodes=(5, 5, 3), spacing_mm=5.0)
    assert len(sc.fixed_nodes) == 25
    assert all(sc.nodes_mm[i, 2] == 0.0 for i in sc.fixed_nodes)
    assert sc.top_z_mm == pytest.approx(10.0)


def test_each_environment_pushes_a_different_depth_on_a_smooth_path() -> None:
    sc = build_push_scenario(
        batch_size=5,
        steps=40,
        push_depth_mm=3.0,
        depth_spread=0.5,
        contact_radius_mm=10.0,
    )
    assert sc.tool_traj_mm.shape == (41, 5, 3)
    np.testing.assert_allclose(sc.push_depths_mm, [1.5, 2.25, 3.0, 3.75, 4.5])
    z = sc.tool_traj_mm[:, :, 2]
    # Starts above the surface (clear of the lattice), ends the requested depth below first touch.
    assert (z[0] > sc.top_z_mm + sc.contact_radius_mm).all()
    np.testing.assert_allclose(z[-1], sc.top_z_mm + 10.0 - sc.push_depths_mm)
    assert (np.diff(z, axis=0) <= 1e-12).all()
    # Zero speed at both ends (cosine ease).
    assert np.abs(z[1] - z[0]).max() < np.abs(z[21] - z[20]).max()


def test_a_single_environment_pushes_the_nominal_depth() -> None:
    sc = build_push_scenario(batch_size=1, push_depth_mm=3.0, depth_spread=0.5)
    assert sc.push_depths_mm.tolist() == [3.0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_nodes": (1, 3, 3)},
        {"spacing_mm": 0.0},
        {"push_depth_mm": -1.0},
        {"push_depth_mm": 5.0, "depth_spread": 0.5, "spacing_mm": 5.0},
        {"depth_spread": 1.0},
        {"batch_size": 0},
        {"steps": 0},
        {"start_gap_mm": -1.0},
    ],
)
def test_nonsense_scenarios_are_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        build_push_scenario(**kwargs)  # type: ignore[arg-type]
