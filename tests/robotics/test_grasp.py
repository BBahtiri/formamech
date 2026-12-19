"""Grip check: friction at each contact, the squeeze that holds, the joint torques, the soft pad."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.robotics.grasp import (
    contact_forces,
    friction_ratios,
    grasp_check,
    pad_slip_check,
    smallest_holding_grasp,
)
from piginot.robotics.rigid_body import STANDARD_GRAVITY_M_S2, KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_runs import to_internal

G = -STANDARD_GRAVITY_M_S2[2]
POSE = [0, 45, -100, 0, -35, 0]
GRIPPER = [
    {"link": "tool_tip", "point_mm": [0, 40, 0]},
    {"link": "tool_tip", "point_mm": [0, -40, 0]},
]


def _arm() -> tuple[object, np.ndarray]:
    model = load_builtin_robot("demo_arm_6dof")
    return model, to_internal(model, POSE)


def test_two_opposing_fingers_share_the_weight_as_friction() -> None:
    normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    load = np.array(
        [0.0, 0.0, 1.0 * G]
    )  # 1 kg held still: the fingers push it up by m g
    forces = contact_forces(normals, 20.0, load)
    assert np.allclose(forces.sum(axis=0), load, atol=1e-12)
    fn, ft, ratio = friction_ratios(normals, forces, 0.5)
    assert np.allclose(fn, 20.0) and np.allclose(ft, G / 2)
    assert np.allclose(ratio, (G / 2) / (0.5 * 20.0))
    # mu * Fn = m g / 2 at the smallest holding squeeze
    assert smallest_holding_grasp(normals, load, 0.5) == pytest.approx(G, rel=1e-6)


def test_contacts_that_do_not_oppose_cannot_hold_by_squeezing() -> None:
    normals = np.array([[1.0, 0.0, 0.0], [math.sqrt(0.5), math.sqrt(0.5), 0.0]])
    assert smallest_holding_grasp(normals, np.array([0.0, 0.0, G]), 0.5) is None


def test_the_gripper_on_the_demo_arm_holds_and_needs_the_payload_torques() -> None:
    model, q = _arm()
    doc = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=0.5,
        grasp_force_n=20.0,
        friction_mu=0.6,
    )
    assert doc["holds"] and doc["squeeze_imbalance_n"] == pytest.approx(0.0, abs=1e-9)
    weight = 0.5 * G
    assert doc["object"]["load_n"] == pytest.approx([0.0, 0.0, weight])
    for c in doc["contacts"]:
        assert c["normal_force_n"] == pytest.approx(20.0, rel=1e-9)
        assert math.hypot(
            *np.subtract(c["force_on_object_n"], np.multiply(20.0, c["inward_normal"]))
        ) == pytest.approx(weight / 2)
    assert doc["worst_friction_ratio"] == pytest.approx((weight / 2) / (0.6 * 20.0))
    assert doc["min_grasp_force_n"] == pytest.approx(weight / 2 / 0.6, rel=1e-6)
    assert doc["recommended_grasp_force_n"] == pytest.approx(
        1.5 * doc["min_grasp_force_n"]
    )

    # The squeeze is internal to the hand, so the joints carry exactly the object's weight at its
    # centre: the same torques as a 0.5 kg payload at the tool tip.
    tree = KinematicTree(model, payload_link="tool_tip")
    payload = (
        tree.gravity_torques(q, payload_kg=0.5)[0].numpy()
        - tree.gravity_torques(q, payload_kg=0.0)[0].numpy()
    )
    assert np.allclose(doc["joint_torques"]["contact_torques"], payload, atol=1e-9)
    assert doc["joint_torques"]["includes_gravity"]
    assert doc["joint_torques"]["within_effort_limits"] is True
    assert "tactile" not in doc and len(doc["receipt_sha256"]) == 64


def test_an_object_shaken_upwards_needs_a_harder_grip() -> None:
    model, q = _arm()
    still = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=0.5,
        grasp_force_n=5.0,
        friction_mu=0.6,
    )
    shaken = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=0.5,
        grasp_force_n=5.0,
        friction_mu=0.6,
        object_acceleration_m_s2=(0.0, 0.0, 2.0 * G),
    )
    assert still["holds"] and not shaken["holds"]
    assert shaken["min_grasp_force_n"] == pytest.approx(
        3.0 * still["min_grasp_force_n"], rel=1e-6
    )


def test_a_grip_that_already_slips_skips_the_pad_and_says_why() -> None:
    model, q = _arm()
    doc = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=5.0,
        grasp_force_n=1.0,
        friction_mu=0.6,
        tactile=True,
    )
    assert not doc["holds"]
    assert doc["tactile"] == {
        "available": False,
        "reason": doc["tactile"]["reason"],
        "fem_solves": 0,
    }
    assert "smallest holding force" in doc["tactile"]["reason"]


@pytest.mark.parametrize(
    ("contacts", "kwargs", "message"),
    [
        (GRIPPER[:1], {}, "between 2 and"),
        ([{"link": "no_such_link"}, GRIPPER[1]], {}, "no_such_link"),
        (GRIPPER, {"object_center_mm": None, "friction_mu": 0.0}, "friction_mu"),
        ([{"link": "tool_tip"}, {"link": "tool_tip"}], {}, "object centre"),
        (GRIPPER, {"safety_factor": 0.5}, "safety_factor"),
    ],
)
def test_bad_grips_are_refused_with_the_reason(
    contacts: list[dict[str, object]], kwargs: dict[str, object], message: str
) -> None:
    model, q = _arm()
    args: dict[str, object] = {
        "object_mass_kg": 0.5,
        "grasp_force_n": 10.0,
        "friction_mu": 0.6,
    }
    args.update(kwargs)
    with pytest.raises((ValueError, KeyError), match=message):
        grasp_check(model, q, contacts=contacts, **args)  # type: ignore[arg-type]


def test_the_soft_pad_is_pressed_to_the_contact_force_and_sheared_until_half_of_it_slips() -> (
    None
):
    pad = pad_slip_check(
        normal_force_n=20.0,
        tangential_force_n=2.5,
        object_radius_mm=30.0,
        youngs_modulus_mpa=2.0,
        poisson_ratio=0.48,
        friction_mu=0.6,
    )
    assert pad["available"]
    assert abs(pad["press_force_error"]) <= 0.05
    assert pad["half_slips_within_sweep"]
    t = pad["tangential_force_n"]
    assert all(b > a for a, b in zip(t, t[1:], strict=False))
    share = pad["slipping_share"]
    assert share[0] == 0.0 and share[-1] >= 0.5
    # Half the contact slips before the Coulomb limit of the whole pad is reached.
    half = pad["half_slip_tangential_force_n"]
    assert 2.5 < half < 0.6 * max(pad["normal_force_n"])
    assert pad["pad_margin"] == pytest.approx(1.0 - 2.5 / half)
    assert pad["pad_holds"] is True and pad["slipping_share_at_required"] < 0.5
    # one press or more, then one solve per sheared step
    assert len(pad["shear_mm"]) <= pad["fem_solves"] <= 11


def test_a_pad_too_soft_for_the_squeeze_is_refused_with_what_to_change() -> None:
    pad = pad_slip_check(
        normal_force_n=500.0,
        tangential_force_n=10.0,
        object_radius_mm=30.0,
        youngs_modulus_mpa=0.05,
        poisson_ratio=0.45,
        friction_mu=0.6,
    )
    assert pad["available"] is False
    assert "stiffer pad material" in pad["reason"] and pad["fem_solves"] <= 4


def test_an_off_centre_object_twists_a_pinch_that_point_contacts_cannot_hold() -> None:
    model, q = _arm()
    doc = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=0.5,
        grasp_force_n=20.0,
        friction_mu=0.6,
        object_com_offset_mm=[30.0, 0.0, 0.0],
    )
    twist = doc["twist"]
    assert twist["checked"] and twist["axis"] == pytest.approx(
        [0.0, -1.0, 0.0], abs=1e-9
    )
    # 0.5 kg hanging 30 mm off the line between the fingers: m g times 30 mm about it.
    assert twist["required_n_mm"] == pytest.approx(0.5 * G * 30.0, rel=1e-9)
    assert twist["holds_with_point_contacts"] is False and twist["holds"] is False
    assert "switch on tactile" in twist["note"]
    assert doc["object"]["com_offset_mm"] == [30.0, 0.0, 0.0]
    # On the line between the fingers the offset needs no twist.
    on_line = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=0.5,
        grasp_force_n=20.0,
        friction_mu=0.6,
        object_com_offset_mm=[0.0, 25.0, 0.0],
    )
    assert on_line["twist"]["required_n_mm"] == pytest.approx(0.0, abs=1e-9)
    assert on_line["twist"]["holds"] is True
    three = grasp_check(
        model,
        q,
        contacts=[*GRIPPER, {"link": "tool_tip", "point_mm": [40, 0, 0]}],
        object_mass_kg=0.5,
        grasp_force_n=20.0,
        friction_mu=0.6,
    )
    assert three["twist"]["checked"] is False


def test_soft_fingertips_hold_twist_by_friction_over_their_fem_patch() -> None:
    model, q = _arm()
    doc = grasp_check(
        model,
        q,
        contacts=GRIPPER,
        object_mass_kg=0.5,
        grasp_force_n=20.0,
        friction_mu=0.6,
        object_com_offset_mm=[30.0, 0.0, 0.0],
        tactile=True,
        pad_youngs_modulus_mpa=2.0,
    )
    pad = doc["tactile"]["twist"]
    radius = pad["patch_radius_mm"]
    # The FEM patch is of the size a Hertz contact of a 30 mm sphere on the pad would have, and
    # the twist it holds is between that of a Hertz patch, 3 pi / 16 mu F a, and a uniform one,
    # 2 / 3 mu F a, at the taxel grid's resolution.
    e_star = 2.0 / (1.0 - 0.48**2)
    hertz_a = (3.0 * pad["pressed_force_n"] * 30.0 / (4.0 * e_star)) ** (1.0 / 3.0)
    assert 0.5 * hertz_a < radius < 2.0 * hertz_a
    low = 3.0 * math.pi / 16.0 * 0.6 * pad["pressed_force_n"] * radius
    high = 2.0 / 3.0 * 0.6 * pad["pressed_force_n"] * radius
    assert 0.7 * low < pad["twist_capacity_n_mm"] < 1.3 * high
    twist = doc["twist"]
    assert twist["pads"]["holds_n_mm"] == pytest.approx(
        sum(twist["pads"]["capacity_n_mm"])
    )
    need = twist["required_n_mm"]
    assert twist["holds"] is (need <= twist["pads"]["holds_n_mm"])
    # The squeeze it reports would hold the twist, by the Hertz scaling it uses.
    f_hold = twist["pads"]["normal_force_to_hold_n"]
    held = (
        2.0
        * pad["twist_capacity_n_mm"]
        * (f_hold / pad["pressed_force_n"]) ** (4.0 / 3.0)
    )
    assert held == pytest.approx(need, rel=1e-9)
