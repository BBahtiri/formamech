"""A part loaded until it breaks: beams with a load that can be worked out by hand."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from piginot.contracts.convergence import StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.stateful.crack_growth_3d import CrackGrowthConfig
from piginot.stateful.crack_mesh_3d import FlatCrack
from piginot.stateful.crack_models import BrittleMaterial, CrackModel
from piginot.stateful.part_fracture_3d import (
    DAMAGE_FIELD,
    STRENGTH_FIELD,
    break_part,
    crack_surface,
)
from piginot.stateful.part_histories_3d import PartHistory

LENGTH, WIDTH, HEIGHT = 60.0, 10.0, 12.0
BEAM = make_brick_tet10_mesh(LENGTH, WIDTH, HEIGHT, 12, 2, 2)
CLAMPED = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
#: 120 N in all, down at the free end.
DOWN = TractionBC3D("push", ("x_max",), (0.0, 0.0, -1.0))
#: Tough beside its size, so that it breaks close to its strength in bending.
BRITTLE = BrittleMaterial(30_000.0, 0.2, 0.02, 6.0)


def _break(material: BrittleMaterial = BRITTLE, **how: object) -> PartHistory:
    how = {"max_nodes": 4_000, **how}
    return break_part(
        BEAM,
        material,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[DOWN],
        **how,  # type: ignore[arg-type]
    )


@pytest.fixture(scope="module")
def broken() -> PartHistory:
    return _break(config=CrackGrowthConfig(follow_until=0.3))


def test_a_beam_breaks_at_its_clamp_near_its_bending_strength(
    broken: PartHistory,
) -> None:
    found = broken.findings
    assert broken.converged and found["highest_load_known"] is True
    # Force at which the outer fibre reaches the strength. A cohesive crack lets a beam
    # carry more, at most three times as much.
    by_hand = 6.0 * WIDTH * HEIGHT**2 / 6.0 / LENGTH
    assert by_hand < found["highest_load_n"] < 2.0 * by_hand
    assert found["highest_load_n"] == pytest.approx(
        found["highest_load_factor"] * broken.result.total_load_n
    )
    x, _, z = found["crack_starts_at_mm"]
    assert x < 6.0 and z > HEIGHT - 2.0  # on the stretched side
    assert "x_min" in found["crack_starts_at_faces"]
    assert any("keep that face intact" in w for w in broken.warnings)
    assert found["element_size_at_crack_mm"] == found["length_scale_mm"] / 5.0
    # A crack through part of the section takes its area times the toughness.
    assert 0.2 * WIDTH * HEIGHT < found["crack_area_mm2"] < WIDTH * HEIGHT
    assert found["energy_taken_n_mm"] == pytest.approx(0.02 * found["crack_area_mm2"])
    assert broken.result.energy_balance_error_rel < 0.05


def test_the_states_fit_the_mesh_and_show_the_crack(broken: PartHistory) -> None:
    ids = [s.id for s in broken.states]
    assert ids[0] == "highest_load" and ids[-1] in ("broken", "last")
    own = np.asarray(BEAM.nodes)
    nodes = np.asarray(broken.mesh.nodes)
    np.testing.assert_allclose(nodes[: len(own)], own)
    for state in broken.states:
        damage = state.fields.extra[DAMAGE_FIELD]
        used = state.fields.extra[STRENGTH_FIELD]
        assert len(damage) == len(used) == len(nodes)
        assert np.all((damage >= 0.0) & (damage <= 1.0))
        assert np.all((used >= 0.0) & (used <= 1.0)) and used.max() > 0.99
        assert np.isfinite(state.fields.displacement_mm).all()
    first, last = broken.states[0].fields, broken.states[-1].fields
    assert np.all(last.extra[DAMAGE_FIELD] >= first.extra[DAMAGE_FIELD] - 1.0e-9)
    crack = crack_surface(broken.mesh, last, broken.findings)
    assert crack is not None
    at = crack.at(nodes)
    assert np.all(at[:, 0] < 12.0) and at[:, 2].max() > HEIGHT - 1.0
    assert crack_surface(BEAM, first, {"open_damage": 1.1}) is None


def test_the_history_reads_like_every_other_one(broken: PartHistory) -> None:
    document = broken.result.document()
    history = document["history"]
    assert history["load_n"][0] == 0.0
    assert max(history["load_n"]) == pytest.approx(broken.findings["highest_load_n"])
    assert history["peak_crack_area_mm2"][-1] == broken.findings["crack_area_mm2"]
    assert np.all(np.diff(history["peak_damage"]) >= 0.0)
    # Softer than whole just before it breaks, and it comes from its own mesh.
    assert broken.findings["softer_at_highest_load"] > 0.0
    assert document["mesh_id"] == BEAM.mesh_id


def test_a_face_that_stays_intact_moves_the_crack_away_from_it(
    broken: PartHistory,
) -> None:
    kept = _break(intact_faces=["x_min"])
    length = kept.findings["length_scale_mm"]
    assert kept.findings["crack_starts_at_mm"][0] > length
    assert kept.findings["highest_load_n"] > broken.findings["highest_load_n"]
    assert not any("keep that face intact" in w for w in kept.warnings)


def test_a_part_with_a_crack_breaks_by_its_toughness() -> None:
    # An edge crack through the full width of a strip in tension. K = F s sqrt(pi a) with
    # F = 1.12 - 0.231 r + 10.55 r^2 - 21.72 r^3 + 30.39 r^4 (Tada), r = a / height. That
    # is for ends that are free to turn, so both are pulled and one end is held at its foot.
    strip = make_brick_tet4_mesh(60.0, 2.0, 20.0, 30, 1, 10)
    middles = np.asarray(strip.nodes)[np.asarray(strip.surface_triangles)].mean(axis=1)
    tags = dict(strip.semantic_face_tags)
    tags["foot"] = tuple(i for i in tags["z_min"] if middles[i, 0] < 2.1)
    strip = replace(strip, semantic_face_tags=tags)
    depth, ratio = 5.0, 5.0 / 20.0
    shape = (
        1.12 - 0.231 * ratio + 10.55 * ratio**2 - 21.72 * ratio**3 + 30.39 * ratio**4
    )
    e_modulus, nu, toughness = 70_000.0, 0.22, 0.01
    k_ic = math.sqrt(e_modulus * toughness / (1.0 - nu**2))
    by_hand = k_ic / (shape * math.sqrt(math.pi * depth))
    tip = (30.0, 1.0, 20.0 - depth)
    broken = break_part(
        strip,
        BrittleMaterial(e_modulus, nu, toughness),
        dirichlet_bcs=[
            DirichletBC3D("foot", ("foot",), ("x", "z"), (0.0, 0.0)),
            DirichletBC3D("sides", ("y_min", "y_max"), ("y",), (0.0,)),
        ],
        traction_bcs=[
            TractionBC3D("right", ("x_max",), (1.0, 0.0, 0.0)),
            TractionBC3D("left", ("x_min",), (-1.0, 0.0, 0.0)),
        ],
        crack=FlatCrack((30.0, 1.0, 20.0), (1.0, 0.0, 0.0), depth),
        max_nodes=6_000,
        config=CrackGrowthConfig(follow_until=0.9),
    )
    found = broken.findings
    assert found["highest_load_known"] and found["breaks_suddenly"] is True
    assert found["highest_load_factor"] == pytest.approx(by_hand, rel=0.08)
    assert found["open_crack_load_factor"] is None
    assert np.linalg.norm(np.subtract(found["crack_starts_at_mm"], tip)[[0, 2]]) < 4.0
    assert not any("intact" in w for w in broken.warnings)  # its sides can slide
    assert broken.result.model_id == "phase-field-at1"
    assert STRENGTH_FIELD not in broken.states[0].fields.extra


def test_too_little_time_or_too_few_nodes_are_said() -> None:
    late = _break(config=CrackGrowthConfig(stop_at=time.perf_counter()))
    assert not late.converged and late.findings["highest_load_n"] is None
    assert late.result.convergence.stopped_by is StopCause.TIME_LIMIT
    assert late.states == ()
    few = _break(max_nodes=1_000)
    assert any("Allow more nodes" in w for w in few.warnings)


def test_what_is_missing_is_named() -> None:
    with pytest.raises(ValueError, match="no load"):
        break_part(BEAM, BRITTLE, dirichlet_bcs=[CLAMPED], traction_bcs=[])
    tough = BrittleMaterial(30_000.0, 0.2, 0.02, model=CrackModel.AT2)
    with pytest.raises(ValueError, match="tensile_strength_mpa"):
        _break(tough)
    outside = FlatCrack((90.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2.0)
    with pytest.raises(ValueError, match="does not cut the part"):
        _break(crack=outside)
