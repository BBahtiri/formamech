"""A part under other loads, and the way back from a load to its place in the family."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, FemRequest3D, TractionBC3D
from piginot.fem.part_family_3d import NotOfTheFamilyError, PartFamily, PartMembers
from tests.rubber_bar_helpers import bar_request, rubber

_PUSH = (0.0, 0.0, -0.04)


def _two_loads() -> FemRequest3D:
    return dataclasses.replace(
        bar_request(_PUSH),
        traction_bcs=(
            TractionBC3D("a", ("x_max",), _PUSH),
            TractionBC3D("b", ("z_max",), (0.0, 0.01, 0.0)),
        ),
    )


def _moved() -> FemRequest3D:
    held = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    moved = DirichletBC3D("moved", ("x_max",), ("z",), (-12.0,))
    return dataclasses.replace(
        bar_request(), traction_bcs=(), dirichlet_bcs=(held, moved)
    )


@pytest.mark.parametrize("base", [bar_request(_PUSH), _two_loads(), _moved()])
def test_a_member_is_found_again_at_its_place(base: FemRequest3D) -> None:
    members = PartMembers(base, PartFamily())
    assert len(members.names()) == members.numbers
    for i, place in enumerate(members.places(12)):
        found = members.place_of(members.member(place, f"m{i}"))
        np.testing.assert_allclose(found, place, atol=1.0e-9)


def test_the_part_itself_is_a_member_and_larger_or_turned_loads_lie_beyond() -> None:
    base = bar_request(_PUSH)
    members = PartMembers(base, PartFamily(load_from=0.5, load_to=1.5, turn_deg=10.0))
    np.testing.assert_allclose(members.place_of(base), 0.5, atol=1.0e-12)
    assert members.place_of(members.loaded("large", size=2.0))[0] == pytest.approx(1.5)
    turned = members.place_of(members.loaded("turned", tilt_deg=(20.0, 0.0)))
    assert np.max(np.abs(turned[1:] - 0.5)) == pytest.approx(1.0)


def test_a_load_is_asked_for_in_words_of_the_part() -> None:
    members = PartMembers(_two_loads(), PartFamily())
    request = members.loaded(
        "asked",
        size=2.0,
        face_factors={"z_max": 0.5},
        tractions_mpa={"x_max": (0.0, 0.0, -0.05)},
    )
    first, second = request.traction_bcs
    assert first.traction_mpa == pytest.approx((0.0, 0.0, -0.05))
    assert second.traction_mpa == pytest.approx((0.0, 0.01, 0.0))
    # Tilting moves the largest load towards the direction that is named for it.
    towards = members.tilts[0]
    tilted = members.loaded("tilted", tilt_deg=(30.0, 0.0)).traction_bcs[0]
    push = np.asarray(tilted.traction_mpa) / 0.04
    assert push @ towards == pytest.approx(np.sin(np.radians(30.0)))
    assert push @ (0.0, 0.0, -1.0) == pytest.approx(np.cos(np.radians(30.0)))


def test_a_load_on_a_face_without_one_and_a_tilt_of_nothing_are_refused() -> None:
    with pytest.raises(ValueError, match=r"no load acts on y_max\. Loaded: x_max"):
        PartMembers(bar_request(_PUSH), PartFamily()).loaded(
            "a", face_factors={"y_max": 2.0}
        )
    moved = PartMembers(_moved(), PartFamily())
    assert moved.tilts.shape == (0, 3)
    with pytest.raises(ValueError, match="could be tilted"):
        moved.loaded("b", tilt_deg=(5.0, 0.0))
    assert moved.loaded("c", size=0.5).dirichlet_bcs[1].values_mm == (-6.0,)


def test_what_is_no_member_says_why() -> None:
    base = bar_request(_PUSH)
    members = PartMembers(base, PartFamily())
    two = _two_loads()
    pair = PartMembers(two, PartFamily())
    fixed = PartMembers(two, PartFamily(shift=0.0))
    on_two = dataclasses.replace(
        base,
        traction_bcs=(
            TractionBC3D("a", ("x_max",), _PUSH),
            TractionBC3D("b", ("z_max",), _PUSH),
        ),
    )
    spread = PartMembers(on_two, PartFamily())
    for who, request, why in (
        (members, bar_request(_PUSH, material=rubber(4.0)), "another material"),
        (members, bar_request(_PUSH, loaded="z_max"), "other faces"),
        (members, members.loaded("none", size=0.0), "nothing pushes"),
        (members, members.loaded("back", size=-1.0), "nothing pushes"),
        (
            pair,
            pair.loaded("askew", tractions_mpa={"z_max": (0.01, 0.0, 0.0)}),
            "point in directions",
        ),
        (fixed, fixed.loaded("one", face_factors={"z_max": 1.1}), "grow together"),
        (spread, spread.loaded("one", face_factors={"z_max": 1.1}), "spread over"),
    ):
        with pytest.raises(NotOfTheFamilyError, match=why):
            who.place_of(request)
