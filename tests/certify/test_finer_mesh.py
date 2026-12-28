"""An optimised design is solved again on finer meshes before it counts as verified."""

from __future__ import annotations

import numpy as np

from piginot.certify.finer_mesh import (
    HOLDS_WITHIN,
    MESH_CHECK_SCHEMA,
    DisplacementLimit,
    MeshCheckBudget,
    MeshSolution,
    check_on_finer_meshes,
    pieces_of,
    solid_part_of,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh


def _mesh() -> CanonicalMesh3D:
    return make_brick_tet4_mesh(12.0, 6.0, 6.0, nx=2, ny=1, nz=1)


def _solver(value_of_nodes):
    def solve(mesh: CanonicalMesh3D) -> MeshSolution:
        value = value_of_nodes(len(mesh.nodes))
        return MeshSolution(value, 10.0 * value, np.zeros((len(mesh.nodes), 3)))

    return solve


def _check(value_of_nodes, **kwargs):
    kwargs.setdefault("design_max_displacement_mm", 0.3)
    kwargs.setdefault("design_compliance_mj", 3.0)
    return check_on_finer_meshes(
        _mesh(),
        _solver(value_of_nodes),
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.3,
        **kwargs,
    )


def test_settled_numbers_hold_and_are_those_of_the_finest_mesh() -> None:
    check = _check(lambda n: 1.0 - 2.0 / n)
    doc = check.document()
    assert check.holds and doc["status"] == "HOLDS"
    assert doc["schema"] == MESH_CHECK_SCHEMA
    assert doc["meshes"][-1]["change"] <= HOLDS_WITHIN
    assert doc["max_displacement_mm"] == doc["meshes"][-1]["max_displacement_mm"]
    assert doc["design_mesh"]["max_displacement_mm"] == 0.3
    assert doc["fem_solves"] == len(doc["meshes"]) >= 2
    # Every mesh is finer than the one before.
    nodes = [m["nodes"] for m in doc["meshes"]]
    assert nodes == sorted(set(nodes))


def test_over_the_limit_on_the_finer_mesh_names_the_limit_to_ask_for() -> None:
    check = _check(
        lambda n: 0.9 - 2.0 / n,
        design_max_displacement_mm=0.3,
        limit=DisplacementLimit(0.5, "design_mesh_limit_mm", 0.5),
    )
    assert check.status == "EXCEEDS_LIMIT" and not check.holds
    finest = check.max_displacement_mm
    assert finest is not None and finest > 0.5
    asked = check.suggested_arguments["design_mesh_limit_mm"]
    # The optimiser works on its own mesh, so what it is held to is in that mesh's numbers.
    assert 0.0 < asked <= 0.5 * 0.3 / finest

    # An optimiser that did not even reach what it was held to gets no lower figure.
    unreached = _check(
        lambda n: 0.9 - 2.0 / n,
        design_max_displacement_mm=0.3,
        limit=DisplacementLimit(0.5, "design_mesh_limit_mm", 0.2),
    )
    assert unreached.status == "EXCEEDS_LIMIT"
    assert not unreached.suggested_arguments
    assert "found no shape that keeps 0.2 mm" in unreached.reason


def test_numbers_that_keep_moving_do_not_hold() -> None:
    check = _check(lambda n: float(n), budget=MeshCheckBudget(max_dofs=3_000))
    assert check.status == "STILL_CHANGES" and not check.holds
    assert all(3 * m["nodes"] <= 3_000 for m in check.document()["meshes"])


def test_nothing_that_fits_the_budget_is_not_checked() -> None:
    for budget in (MeshCheckBudget(max_solves=0), MeshCheckBudget(max_dofs=10)):
        check = _check(lambda n: 1.0, budget=budget)
        assert check.status == "NOT_CHECKED" and not check.holds
        assert check.max_displacement_mm is None and check.fem_solves == 0
    # One finer mesh can not say that the numbers have settled.
    once = _check(lambda n: 1.0, budget=MeshCheckBudget(max_solves=1))
    assert once.status == "NOT_CHECKED" and once.fem_solves == 1


def test_a_solve_that_gives_nothing_ends_the_check() -> None:
    check = check_on_finer_meshes(
        _mesh(),
        lambda mesh: None,
        design_max_displacement_mm=0.3,
        design_compliance_mj=3.0,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.3,
    )
    assert check.status == "NOT_CHECKED" and check.fem_solves == 1
    assert "did not converge" in check.reason


def test_a_mesh_that_cannot_be_solved_says_why() -> None:
    def fails(mesh: CanonicalMesh3D) -> MeshSolution | None:
        raise ValueError("the supports do not hold the part")

    check = check_on_finer_meshes(
        _mesh(),
        fails,
        design_max_displacement_mm=0.3,
        design_compliance_mj=3.0,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.3,
    )
    assert check.status == "NOT_CHECKED" and check.fem_solves == 1
    assert "the supports do not hold the part" in check.reason


def test_solid_part_keeps_the_face_tags_of_what_is_left() -> None:
    mesh = _mesh()
    centres = np.asarray(mesh.nodes)[np.asarray(mesh.cells)].mean(axis=1)
    part = solid_part_of(mesh, centres[:, 2] < 4.0)
    nodes = np.asarray(part.nodes)
    assert len(part.cells) == int(np.sum(centres[:, 2] < 4.0)) < len(mesh.cells)
    triangles = np.asarray(part.surface_triangles)
    for tag, x in (("x_min", 0.0), ("x_max", 12.0)):
        faces = part.semantic_face_tags[tag]
        assert faces and np.allclose(nodes[triangles[list(faces)]][..., 0], x)
    # Faces that taking material away laid open belong to no face of the block.
    tagged = {i for faces in part.semantic_face_tags.values() for i in faces}
    assert len(tagged) < len(part.surface_triangles)
    whole = solid_part_of(mesh, np.ones(len(mesh.cells), dtype=bool))
    assert len(whole.surface_triangles) == len(mesh.surface_triangles)


def test_cells_that_share_no_face_are_separate_pieces() -> None:
    mesh = _mesh()
    assert pieces_of(mesh) == 1
    centres = np.asarray(mesh.nodes)[np.asarray(mesh.cells)].mean(axis=1)
    ends = solid_part_of(mesh, (centres[:, 0] < 3.0) | (centres[:, 0] > 9.0))
    assert pieces_of(ends) >= 2
