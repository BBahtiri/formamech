"""The laws put together over a part: forces, tangent and energy belong to each other."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.visco_hysteresis_3d import MullinsDamageSpec
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.stateful.constitutive import ConstitutiveModel, StatelessHyperelasticModel
from piginot.stateful.j2_advanced import FiniteStrainJ2Config, FiniteStrainJ2Plasticity
from piginot.stateful.law_assembly_3d import LawAssembly, LawMesh3D, LawOfElements
from piginot.stateful.rubber import SofteningRubber, moduli_at_rest
from piginot.stateful.viscoelastic import MaxwellBranch

RUBBER = neo_hookean_material_spec(2.0, 0.45)
LAWS: dict[str, tuple[ConstitutiveModel, float]] = {
    "elastic": (StatelessHyperelasticModel(RUBBER), 0.1),
    "steel past yield": (
        FiniteStrainJ2Plasticity(
            FiniteStrainJ2Config(
                youngs_modulus_mpa=210_000.0,
                poisson_ratio=0.3,
                yield_stress_mpa=355.0,
                linear_hardening_mpa=2_000.0,
            )
        ),
        0.01,
    ),
    "softening rubber": (
        SofteningRubber(
            RUBBER,
            mullins=MullinsDamageSpec(),
            branches=(MaxwellBranch(0.3, 0.5), MaxwellBranch(0.2, 5.0)),
        ),
        0.1,
    ),
}


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("back", [False, True], ids=["loading", "unloading"])
@pytest.mark.parametrize("torn", [False, True], ids=["whole", "torn in part"])
def test_force_is_the_slope_of_the_potential_and_tangent_that_of_the_force(
    name: str, back: bool, torn: bool
) -> None:
    law, size = LAWS[name]
    mesh = make_brick_tet10_mesh(2.0, 1.0, 1.0, 2, 1, 1)
    body = LawMesh3D(mesh, law)
    nodes = np.asarray(mesh.nodes)
    rng = np.random.default_rng(1)
    u1 = (nodes @ (size * rng.standard_normal((3, 3)))).reshape(-1)
    u1 += 0.1 * size * rng.standard_normal(u1.size)
    rest = np.broadcast_to(np.eye(3), (*body.w_vol.shape, 3, 3)).copy()
    first = body.assemble(u1, rest, body.initial_state(), 0.2)
    assert first.admissible
    u2 = (0.8 if back else 1.3) * u1
    left = rng.uniform(0.0, 1.0, body.w_vol.shape) if torn else None

    def at(u: np.ndarray, tangent: bool = False) -> LawAssembly:
        return body.assemble(
            u, first.gradient, first.state, 0.2, tangent=tangent, left=left
        )

    here = at(u2, tangent=True)
    assert here.admissible and here.tangent is not None
    if left is not None:
        # The stress is that in what is left, so it is the one of the whole section.
        whole = body.assemble(u2, first.gradient, first.state, 0.2)
        np.testing.assert_allclose(here.piola, whole.piola)
        assert here.free_energy < whole.free_energy
    way = rng.standard_normal(u2.size)
    h = 1.0e-6 * size
    plus, minus = at(u2 + h * way), at(u2 - h * way)
    assert (plus.potential - minus.potential) / (2.0 * h) == pytest.approx(
        float(here.internal_force @ way), rel=1.0e-6
    )
    change = (plus.internal_force - minus.internal_force) / (2.0 * h)
    np.testing.assert_allclose(
        here.tangent @ way, change, atol=1.0e-5 * float(np.max(np.abs(change)))
    )
    assert abs(here.tangent - here.tangent.T).max() < 1.0e-9 * abs(here.tangent).max()


@pytest.mark.parametrize("name", LAWS)
def test_nothing_is_gained_from_a_closed_loop(name: str) -> None:
    """Stretched and brought back in many steps: what is lost is what was put in."""
    law, size = LAWS[name]
    mesh = make_brick_tet10_mesh(1.0, 1.0, 1.0, 1, 1, 1)
    body = LawMesh3D(mesh, law)
    nodes = np.asarray(mesh.nodes)
    pull = np.zeros_like(nodes)
    pull[:, 0], pull[:, 1:] = nodes[:, 0], -0.4 * nodes[:, 1:]
    rest = np.broadcast_to(np.eye(3), (*body.w_vol.shape, 3, 3)).copy()
    now = body.assemble(np.zeros(nodes.size), rest, body.initial_state(), 1.0)
    start = now.free_energy
    work = lost = 0.0
    steps = 400
    before = 0.0
    for k in range(1, steps + 1):
        amount = 2.0 * size * (1.0 - abs(2.0 * k / steps - 1.0))
        new = body.assemble(
            (amount * pull).reshape(-1), now.gradient, now.state, 0.02, tangent=False
        )
        assert new.admissible and new.dissipation >= -1.0e-12
        work += (
            0.5
            * float((new.internal_force + now.internal_force) @ pull.reshape(-1))
            * (amount - before)
        )
        lost += new.dissipation
        now, before = new, amount
    # Both rubber losses and plastic flow use up work. An elastic part gives it back.
    if name == "elastic":
        assert abs(work) < 1.0e-9
    else:
        assert lost > 0.0
    assert work == pytest.approx(
        now.free_energy - start + lost, abs=0.01 * (lost + 1e-9)
    )


def test_a_metal_at_its_yield_stress_is_stiff_until_it_is_loaded_on() -> None:
    """Rounding must not make the first iteration of an unloading step a soft one."""
    law, _ = LAWS["steel past yield"]
    stretch = torch.diag(torch.tensor([1.02, 0.991, 0.991], dtype=torch.float64))[None]
    eye = torch.eye(3, dtype=torch.float64)[None]
    loaded = law.update(eye, stretch, law.initial_state((1,)), 1.0)
    assert float(loaded.state_new["eq_plastic_strain"]) > 0.01
    again = law.update(stretch, stretch, loaded.state_new, 1.0)
    axial = float(again.algorithmic_tangent[0, 0, 0, 0, 0])
    assert axial > 200_000.0
    assert float(again.dissipation) == 0.0
    # Loaded on, it flows with the slope of its hardening.
    on = torch.diag(torch.tensor([1.021, 0.9905, 0.9905], dtype=torch.float64))[None]
    shear = law.update(stretch, on, loaded.state_new, 1.0).algorithmic_tangent[0]
    assert float(shear[0, 0, 0, 0] - shear[0, 0, 1, 1]) < 0.2 * axial


def test_guiding_the_iteration_changes_the_tangent_and_nothing_else() -> None:
    law, size = LAWS["steel past yield"]
    mesh = make_brick_tet10_mesh(2.0, 1.0, 1.0, 2, 1, 1)
    body = LawMesh3D(mesh, law)
    nodes = np.asarray(mesh.nodes)
    rng = np.random.default_rng(3)
    u, other = (
        (nodes @ (size * rng.standard_normal((3, 3)))).reshape(-1) for _ in range(2)
    )
    rest = np.broadcast_to(np.eye(3), (*body.w_vol.shape, 3, 3)).copy()
    start = body.initial_state()
    plain = body.assemble(u, rest, start, 1.0)
    came_from = body.assemble(other, rest, start, 1.0)
    guided = body.assemble(u, rest, start, 1.0, after=came_from)
    np.testing.assert_array_equal(guided.internal_force, plain.internal_force)
    assert guided.potential == plain.potential
    for name, values in plain.state.items():
        torch.testing.assert_close(guided.state[name], values, rtol=0.0, atol=0.0)
    # Stiffer in shear, which is small beside the volume change of a flowing metal, and
    # still a tangent that conjugate gradients can solve with.
    whole = plain.stiffness.toarray(), guided.stiffness.toarray()
    scale = float(np.max(np.abs(whole[0])))
    assert np.max(np.abs(whole[1] - whole[0])) > 1.0e-3 * scale
    assert np.max(np.abs(whole[1] - whole[1].T)) < 1.0e-9 * scale
    assert np.linalg.eigvalsh(whole[1] - whole[0])[-1] > 1.0e-3 * scale
    way = rng.standard_normal((40, u.size))
    assert np.all(np.einsum("ki,ij,kj->k", way, whole[1], way) > 0.0)
    # Where the iteration ends up where it expected to, it is the consistent one.
    again = body.assemble(u, rest, start, 1.0, after=guided)
    assert abs(again.tangent - plain.tangent).max() < 1.0e-9 * scale


def test_two_parts_with_a_law_each_are_as_two_meshes() -> None:
    mesh = make_brick_tet10_mesh(2.0, 1.0, 1.0, 2, 1, 1)
    steel, rubber = LAWS["steel past yield"][0], LAWS["softening rubber"][0]
    both = merge_3d_parts([("a", mesh, RUBBER), ("b", mesh, RUBBER)]).mesh
    cells, count = len(mesh.cells), 3 * len(mesh.nodes)
    pair = LawMesh3D(
        both,
        (LawOfElements(steel, 0, cells), LawOfElements(rubber, cells, 2 * cells)),
    )
    u = 0.01 * np.random.default_rng(7).standard_normal((2, count))
    rest = np.broadcast_to(np.eye(3), (*pair.w_vol.shape, 3, 3)).copy()
    whole = pair.assemble(u.reshape(-1), rest, pair.initial_state(), 0.2)
    assert whole.tangent is not None
    potential = 0.0
    for k, law in enumerate((steel, rubber)):
        alone = LawMesh3D(mesh, law)
        part = alone.assemble(u[k], rest[:cells], alone.initial_state(), 0.2)
        assert part.tangent is not None
        own = slice(k * count, (k + 1) * count)
        np.testing.assert_allclose(whole.internal_force[own], part.internal_force)
        apart = whole.tangent[own, own] - part.tangent
        assert abs(apart).max() < 1.0e-9 * abs(part.tangent).max()
        potential += part.potential
        for name, values in part.state.items():
            rows = slice(k * cells, (k + 1) * cells)
            torch.testing.assert_close(whole.state[name][rows], values)
    assert whole.potential == pytest.approx(potential)
    assert pair.model_id == " + ".join(
        law.state_schema.model_id for law in (steel, rubber)
    )
    with pytest.raises(ValueError, match="exactly one law"):
        LawMesh3D(both, (LawOfElements(steel, 0, cells),))


def test_inverted_part_is_reported_and_not_evaluated() -> None:
    law, _ = LAWS["elastic"]
    mesh = make_brick_tet10_mesh(1.0, 1.0, 1.0, 1, 1, 1)
    body = LawMesh3D(mesh, law)
    rest = np.broadcast_to(np.eye(3), (*body.w_vol.shape, 3, 3)).copy()
    u = np.zeros((len(mesh.nodes), 3))
    u[:, 0] = -2.0 * np.asarray(mesh.nodes)[:, 0]
    out = body.assemble(u.reshape(-1), rest, body.initial_state(), 1.0)
    assert not out.admissible and out.broken_rules == ("det_f_positive",)
    assert out.potential == np.inf


def test_moduli_at_rest_are_those_the_material_was_made_with() -> None:
    assert moduli_at_rest(RUBBER) == pytest.approx((2.0, 0.45))
