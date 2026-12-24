"""The faces of a part are found again on a changed version of it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from piginot.certify.same_place import (
    NotAtSamePlace,
    _middles,
    faces_at_same_place,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh


def _block(length: float, *, nx: int = 4) -> CanonicalMesh3D:
    return make_brick_tet4_mesh(length, 10.0, 6.0, nx=nx, ny=3, nz=2)


def test_each_side_of_a_longer_block_that_stayed_is_found() -> None:
    before, after = _block(20.0), _block(26.0, nx=7)
    stays = ["x_min", "y_min", "y_max", "z_min", "z_max"]
    assert faces_at_same_place(before, stays, after) == {t: (t,) for t in stays}
    with pytest.raises(NotAtSamePlace, match="x_max is not at the same place") as why:
        faces_at_same_place(before, ["x_min", "x_max"], after)
    assert why.value.face == "x_max"
    # Less than half of the long sides is left.
    with pytest.raises(NotAtSamePlace, match="y_min"):
        faces_at_same_place(_block(30.0), ["y_min"], _block(12.0))


@pytest.mark.parametrize("n", [1, 2, 5])
def test_the_pieces_of_a_triangle_are_equal(n: int) -> None:
    at = _middles(n)
    assert len(at) == n * n == len({tuple(np.round(p, 9)) for p in at})
    np.testing.assert_allclose(at.sum(axis=1), 1.0)
    np.testing.assert_allclose(at.mean(axis=0), 1.0 / 3.0)
    assert np.min(at) > 0.0


@pytest.mark.parametrize(("left", "there"), [(0.53, True), (0.47, False)])
def test_what_is_left_of_a_face_is_told_on_a_coarse_mesh(
    left: float, there: bool
) -> None:
    before = make_brick_tet4_mesh(20.0, 12.0, 10.0, nx=2, ny=1, nz=1)
    after = make_brick_tet4_mesh(20.0, 12.0 * left, 13.0, nx=2, ny=1, nz=2)
    if there:
        assert faces_at_same_place(before, ["x_min"], after) == {"x_min": ("x_min",)}
    else:
        with pytest.raises(NotAtSamePlace):
            faces_at_same_place(before, ["x_min"], after)


def test_a_face_that_is_not_on_the_part_is_named() -> None:
    with pytest.raises(NotAtSamePlace, match="face-0099 is not a face of the part"):
        faces_at_same_place(_block(20.0), ["face-0099"], _block(20.0))


def _relabelled(mesh: CanonicalMesh3D, tags: dict[str, tuple[int, ...]]):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    return replace(mesh, semantic_face_tags=tags)


def test_a_face_in_two_pieces_and_two_faces_in_one() -> None:
    whole = _block(20.0)
    triangles = np.asarray(whole.nodes)[np.asarray(whole.surface_triangles)]
    near = triangles.mean(axis=1)[:, 0] < 5.0
    tags = dict(whole.semantic_face_tags)
    top = tags.pop("z_max")
    split = _relabelled(
        whole,
        {
            **tags,
            "top_near": tuple(i for i in top if near[i]),
            "top_far": tuple(i for i in top if not near[i]),
        },
    )
    assert faces_at_same_place(whole, ["z_max"], split) == {
        "z_max": ("top_far", "top_near")
    }
    assert faces_at_same_place(split, ["top_far"], whole) == {"top_far": ("z_max",)}
    with pytest.raises(NotAtSamePlace, match="top_near is one with other faces"):
        faces_at_same_place(split, ["top_far", "top_near"], whole)


def test_bores_are_found_on_a_mesh_of_another_size(tmp_path: Path) -> None:
    pytest.importorskip("gmsh")
    from piginot.cad.importing_3d import generate_3d_mounting_lug_step, import_cad_3d

    step = generate_3d_mounting_lug_step(tmp_path / "lug.step")
    coarse = import_cad_3d(step, mesh_size_mm=6.0)
    fine = import_cad_3d(step, mesh_size_mm=3.0).mesh
    kinds = {f.name: f.kind for f in coarse.faces}
    assert "cylindrical" in kinds.values()
    # The same file, so every name means the same face on both.
    assert faces_at_same_place(coarse.mesh, sorted(kinds), fine) == {
        name: (name,) for name in kinds
    }
