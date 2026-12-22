"""Your own fingertip: contact theory, the saved law, and the grasp check that reads it.

The contact FEM runs for real here on small TET10 pads (about 15 s for a fingertip of three
squeezes).
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet10_mesh
from piginot.robotics.fingertip import (
    FEM_SOLVES,
    FINGERTIP_SCHEMA,
    FingertipLaw,
    FingertipRefusedError,
    measure_fingertip,
    touch_frame,
)
from piginot.robotics.grasp import grasp_check, own_pad_check
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_runs import to_internal

MU = 0.6
RADIUS = 30.0


def _moved(mesh: CanonicalMesh3D, nodes: np.ndarray) -> CanonicalMesh3D:
    return dataclasses.replace(mesh, nodes=tuple(map(tuple, nodes.tolist())))


def dome(side: float = 12.0, height: float = 4.0, rise: float = 0.6) -> CanonicalMesh3D:
    """A square pad whose top (z_max) is a shallow dome over a flat base (z_min)."""
    mesh = make_brick_tet10_mesh(side, side, height, nx=6, ny=6, nz=1)
    p = np.asarray(mesh.nodes)
    out = ((p[:, 0] / side - 0.5) ** 2 + (p[:, 1] / side - 0.5) ** 2) * 2.0
    p[:, 2] *= 1.0 - rise / height * out
    return _moved(mesh, p)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return measure_fingertip(
        dome(),
        contact_faces=["z_max"],
        bonded_faces=["z_min"],
        youngs_modulus_mpa=0.8,
        poisson_ratio=0.45,
        friction_mu=MU,
        object_radius_mm=RADIUS,
        squeeze_force_n=16.0,
    )


def _hertz_law(forces: tuple[float, ...] = (5.0, 10.0, 20.0)) -> dict[str, Any]:
    """A law with the exact powers of a Hertz contact, for checks without a solve."""
    levels = []
    for f in forces:
        half = 0.775 * MU * f
        levels.append(
            {
                "normal_force_n": f,
                "depth_mm": 0.1 * f ** (2.0 / 3.0),
                "patch_radius_mm": 1.5 * f ** (1.0 / 3.0),
                "twist_capacity_n_mm": 0.5 * f ** (4.0 / 3.0),
                "half_slip_tangential_force_n": half,
                "loaded_nodes": 40,
                "shear_mm": [0.0, 0.03 * f ** (2.0 / 3.0), 0.06 * f ** (2.0 / 3.0)],
                "tangential_force_n": [0.0, 0.5 * half, 1.1 * half],
                "slipping_share": [0.0, 0.1, 0.55],
                "normal_force_while_sheared_n": [f, f, f],
            }
        )
    return {
        "schema": FINGERTIP_SCHEMA,
        "levels": levels,
        "friction_mu": MU,
        "object_radius_mm": RADIUS,
        "material": {"youngs_modulus_mpa": 0.8, "poisson_ratio": 0.45},
        "geometry": {"thickness_mm": 4.0},
        "receipt_sha256": "0" * 64,
        "scope": "synthetic",
    }


def test_a_ball_on_a_thick_block_follows_hertz_and_mindlin() -> None:
    """Small press on a block about ten contact radii deep: known answers for every number."""
    side, height, radius, mu, youngs, nu = 16.0, 12.0, 10.0, 0.3, 1.0, 0.3
    mesh = make_brick_tet10_mesh(side, side, height, nx=8, ny=8, nz=3)
    p = np.asarray(mesh.nodes)
    for k in (0, 1):  # finer towards the middle of the face and towards the top
        t = 2.0 * p[:, k] / side - 1.0
        p[:, k] = 0.5 * side * (1.0 + np.sign(t) * np.abs(t) ** 1.8)
    p[:, 2] = height * (1.0 - (1.0 - p[:, 2] / height) ** 1.8)
    e_star = youngs / (1.0 - nu**2)
    squeeze = 4.0 / 3.0 * e_star * math.sqrt(radius) * 0.4**1.5
    doc = measure_fingertip(
        _moved(mesh, p),
        contact_faces=["z_max"],
        bonded_faces=["z_min"],
        youngs_modulus_mpa=youngs,
        poisson_ratio=nu,
        friction_mu=mu,
        object_radius_mm=radius,
        squeeze_force_n=squeeze,
        squeeze_shares=(1.0,),
    )
    (level,) = doc["levels"]
    force, depth = level["normal_force_n"], level["depth_mm"]
    patch = math.sqrt(radius * depth)
    hertz = 4.0 / 3.0 * e_star * math.sqrt(radius) * depth**1.5
    # A block of finite height is stiffer than Hertz's half-space, never softer.
    assert 1.0 < force / hertz < 1.25
    assert level["patch_radius_mm"] == pytest.approx(patch, rel=0.08)
    assert level["twist_capacity_n_mm"] == pytest.approx(
        3.0 * math.pi / 16.0 * mu * force * patch, rel=0.12
    )
    # Mindlin: half of the normal force slips once T / (mu N) = 1 - (1 - 0.5^(2/3))^1.5.
    mindlin = 1.0 - (1.0 - 0.5 ** (2.0 / 3.0)) ** 1.5
    assert level["half_slip_tangential_force_n"] / (mu * force) == pytest.approx(
        mindlin, rel=0.1
    )


def test_a_domed_fingertip_is_measured_at_three_squeezes(
    report: dict[str, Any],
) -> None:
    levels = report["levels"]
    assert len(levels) == FEM_SOLVES == report["fem"]["fem_solves"]
    forces = [lv["normal_force_n"] for lv in levels]
    assert forces == pytest.approx([4.0, 8.0, 16.0], rel=0.081)
    assert report["range_n"] == [forces[0], forces[-1]]
    for key in ("depth_mm", "patch_radius_mm", "twist_capacity_n_mm"):
        values = [lv[key] for lv in levels]
        assert values == sorted(values) and values[0] > 0.0
    for lv in levels:
        share = lv["half_slip_tangential_force_n"] / (MU * lv["normal_force_n"])
        # The contact lets go before the whole of it slides, but not long before.
        assert 0.6 < share < 1.0
        assert lv["slipping_share"][0] == 0.0 and lv["slipping_share"][-1] >= 0.5
        assert lv["tangential_force_n"] == sorted(lv["tangential_force_n"])
    geometry = report["geometry"]
    assert geometry["touch_mm"] == pytest.approx([6.0, 6.0, 4.0], abs=1e-6)
    assert geometry["thickness_mm"] == pytest.approx(4.0, abs=1e-6)
    assert report["sticking_share_of_friction"] < 1.0


def test_the_pad_is_found_whichever_way_the_part_was_drawn() -> None:
    mesh = dome()
    p = np.asarray(mesh.nodes)
    turned = _moved(mesh, np.stack([p[:, 2], p[:, 0], p[:, 1]], axis=1) + 100.0)
    frame = touch_frame(turned, ["z_max"], ["z_min"], RADIUS)
    assert frame.normal == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert frame.touch_mm == pytest.approx([104.0, 106.0, 106.0], abs=1e-6)
    assert frame.shear_axis_name in "yz"
    assert frame.thickness_mm == pytest.approx(4.0)


def test_faces_that_cannot_be_pressed_are_refused_with_the_reason() -> None:
    mesh = dome()
    with pytest.raises(LookupError, match="no face 'tip'"):
        touch_frame(mesh, ["tip"], ["z_min"], RADIUS)
    with pytest.raises(ValueError, match="cannot both touch"):
        touch_frame(mesh, ["z_max"], ["z_max"], RADIUS)
    with pytest.raises(ValueError, match="wraps too far"):
        touch_frame(mesh, ["x_min", "x_max", "y_min", "y_max"], ["z_min"], RADIUS)
    # A dish: the ball rests on its rim, not on the middle that was named.
    dish = dome(rise=-1.5)
    nodes = np.asarray(dish.nodes)
    top = dish.semantic_face_tags["z_max"]
    middle = tuple(
        t
        for t in top
        if np.all(np.abs(nodes[list(dish.surface_triangles[t])][:, :2] - 6.0) < 2.1)
    )
    tags = {**dish.semantic_face_tags, "middle": middle}
    split = dataclasses.replace(dish, semantic_face_tags=tags)
    with pytest.raises(ValueError, match="reaches another face"):
        touch_frame(split, ["middle"], ["z_min"], RADIUS)
    assert touch_frame(split, ["z_max"], ["z_min"], RADIUS).thickness_mm > 4.0


def _measure(mesh: CanonicalMesh3D, **changes: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "contact_faces": ["z_max"],
        "bonded_faces": ["z_min"],
        "youngs_modulus_mpa": 0.8,
        "poisson_ratio": 0.45,
        "friction_mu": MU,
        "object_radius_mm": RADIUS,
        "squeeze_force_n": 16.0,
        **changes,
    }
    return measure_fingertip(mesh, **args)


def test_a_coarse_mesh_and_a_pad_too_soft_say_what_to_change() -> None:
    with pytest.raises(FingertipRefusedError, match="mesh the part finer") as coarse:
        _measure(dome(), youngs_modulus_mpa=80.0)
    assert coarse.value.fem_solves == 1
    with pytest.raises(FingertipRefusedError, match="lower squeeze_force_n"):
        _measure(dome(), squeeze_force_n=2000.0)
    # Out of time: it says how fine a mesh would fit.
    with pytest.raises(FingertipRefusedError, match=r"coarser .* \(about \d+ nodes\)"):
        _measure(dome(), deadline=time.perf_counter() + 0.4)
    with pytest.raises(ValueError, match="friction_mu must be positive"):
        _measure(dome(), friction_mu=0.0)


def test_the_law_follows_the_measured_squeezes_and_says_where_it_ends() -> None:
    law = FingertipLaw(_hertz_law())
    pad = law.at(7.0)
    assert pad.inside_range
    assert pad.depth_mm == pytest.approx(0.1 * 7.0 ** (2.0 / 3.0), rel=1e-9)
    assert pad.twist_capacity_n_mm == pytest.approx(0.5 * 7.0 ** (4.0 / 3.0), rel=1e-9)
    assert pad.half_slip_tangential_force_n == pytest.approx(0.775 * MU * 7.0, rel=1e-9)
    assert not law.at(2.0).inside_range and not law.at(30.0).inside_range
    assert law.at(0.0).half_slip_tangential_force_n == 0.0
    shares = [law.slipping_share(7.0, t) for t in np.linspace(0.0, 3.3, 9)]
    assert shares == sorted(shares) and shares[0] == 0.0
    assert law.shear_mm(7.0, 0.0) == 0.0
    with pytest.raises(ValueError, match=r"robotics\.fingertip_pad"):
        FingertipLaw({"schema": "something else"})


def _pinch(**changes: Any) -> dict[str, Any]:
    model = load_builtin_robot("demo_arm_6dof")
    args: dict[str, Any] = {
        "contacts": [
            {"link": "tool_tip", "point_mm": [0, 40, 0]},
            {"link": "tool_tip", "point_mm": [0, -40, 0]},
        ],
        "object_mass_kg": 1.0,
        "grasp_force_n": 20.0,
        "friction_mu": MU,
        "object_radius_mm": RADIUS,
        "fingertip": FingertipLaw(_hertz_law()),
        **changes,
    }
    q = to_internal(model, [0, 45, -100, 0, -35, 0])
    return grasp_check(model, q, **args)


def test_the_grasp_check_reads_the_fingertip_without_a_solve() -> None:
    doc = _pinch()
    pad = doc["tactile"]
    assert doc["holds"] and pad["available"] and pad["own_fingertip"]
    assert pad["fem_solves"] == 0
    weight = 9.80665 / 2.0
    assert pad["required_tangential_force_n"] == pytest.approx(weight, rel=1e-6)
    half = 0.775 * MU * 20.0
    assert pad["half_slip_tangential_force_n"] == pytest.approx(half)
    assert pad["pad_margin"] == pytest.approx(1.0 - weight / half)
    # Point contacts hold from weight / mu; the pads let go earlier, so they need more.
    assert doc["min_grasp_force_n"] == pytest.approx(weight / MU, rel=1e-4)
    from_pads = pad["pads_hold_from"]
    assert not from_pads["at_range_end"]
    assert from_pads["grasp_force_n"] == pytest.approx(weight / MU / 0.775, rel=1e-3)
    assert doc["recommended_grasp_force_n"] == pytest.approx(
        1.5 * from_pads["grasp_force_n"]
    )


def test_pads_that_slip_or_swivel_are_reported_where_points_would_hold() -> None:
    # Just inside the Coulomb cone at each point, past half slip on the pads.
    slips = _pinch(object_mass_kg=2.2)
    assert slips["holds"] and slips["tactile"]["pad_holds"] is False
    assert slips["tactile"]["slipping_share_at_required"] == 1.0
    swivels = _pinch(object_com_offset_mm=[15.0, 0.0, 0.0])
    twist = swivels["twist"]
    assert twist["pads"]["holds_n_mm"] == pytest.approx(20.0 ** (4.0 / 3.0), rel=1e-6)
    assert twist["holds"] is False
    assert swivels["tactile"]["pads_hold_from"] is None


def test_the_contact_that_the_pads_lose_first_is_the_one_shown() -> None:
    doc = _hertz_law()
    for level, share in zip(doc["levels"], (0.4, 0.5, 0.58), strict=True):
        level["half_slip_tangential_force_n"] = share * level["normal_force_n"]
    law = FingertipLaw(doc)
    # Friction alone names the second contact (0.40 against 0.38 of its squeeze); its pad,
    # pressed harder, uses more of its friction before half of it slips.
    pad = own_pad_check(law, np.array([5.0, 20.0]), np.array([1.9, 8.0]))
    assert pad["contact"] == 0 and pad["pad_margin"] == pytest.approx(0.05)
    # A contact that was not measured is never hidden behind one that was.
    far = own_pad_check(law, np.array([20.0, 90.0]), np.array([1.0, 1.0]))
    assert far["contact"] == 1 and "squeeze_force_n 90" in far["reason"]


def test_a_squeeze_or_object_that_was_not_measured_is_not_guessed() -> None:
    far = _pinch(grasp_force_n=60.0)["tactile"]
    assert far["available"] is False and "squeeze_force_n 60" in far["reason"]
    # The squeeze that would hold is still known from the measured range.
    assert far["pads_hold_from"]["grasp_force_n"] < 20.0
    light = _pinch(object_mass_kg=0.05)["tactile"]["pads_hold_from"]
    assert light["at_range_end"] and light["grasp_force_n"] <= 5.0
    with pytest.raises(ValueError, match="measured with object_radius_mm 30"):
        _pinch(object_radius_mm=12.0)
    with pytest.raises(ValueError, match=r"measured with friction_mu 0\.6"):
        _pinch(friction_mu=0.9)
