"""Where on a face a tool goes by itself: the middle, unless there is a hole."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.geometry.face_places_3d import place_on_face
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from tests.geometry.shapes_3d import ball, pin, plate_with_gap


def test_plain_face_has_its_middle() -> None:
    place = place_on_face(make_brick_tet4_mesh(40.0, 20.0, 4.0, 3, 3, 1), "x_max")
    assert place.point_mm == pytest.approx((40.0, 10.0, 2.0))
    assert place.normal == pytest.approx((1.0, 0.0, 0.0))
    assert not place.beside_middle


def test_hole_away_from_the_middle_changes_nothing() -> None:
    place = place_on_face(plate_with_gap((4.0, 10.0), (6.0, 14.0)), "z_max")
    assert not place.beside_middle
    assert place.point_mm[2] == pytest.approx(4.0)


def test_hole_in_the_middle_leads_to_the_widest_place() -> None:
    # Left of the hole are 18 mm, right of it 14 mm.
    place = place_on_face(plate_with_gap((18.0, 26.0), (6.0, 14.0)), "z_max")
    assert place.beside_middle
    assert place.point_mm == pytest.approx((9.0, 10.0, 4.0), abs=1.5)
    assert place.normal == pytest.approx((0.0, 0.0, 1.0))


def test_bent_face_is_met_where_it_is() -> None:
    # The middle of a face of a ball lies inside the ball.
    place = place_on_face(ball(10.0, 6), "z_max")
    assert not place.beside_middle
    assert place.point_mm == pytest.approx((0.0, 0.0, 10.0), abs=0.3)
    side = place_on_face(pin(5.0, 20.0, 4), "x_max")
    assert not side.beside_middle
    assert np.hypot(*side.point_mm[:2]) == pytest.approx(5.0, abs=0.2)
