"""The law of rubber that a crack takes the stiffness from."""

from __future__ import annotations

import pytest
import torch

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.physics import consistent_tangent, energy_density, first_piola
from piginot.stateful.crack_rubber import CrackedRubber

ONE = torch.eye(3, dtype=torch.float64)
YEOH = MaterialSpec(
    name="rubber",
    model="yeoh",
    properties={
        "c10": CanonicalQuantity(0.5, Unit.MPA),
        "c20": CanonicalQuantity(0.05, Unit.MPA),
        "c30": CanonicalQuantity(0.0, Unit.MPA),
        "bulk_modulus": CanonicalQuantity(50.0, Unit.MPA),
    },
)


@pytest.fixture
def stretched() -> tuple[torch.Tensor, torch.Tensor]:
    """Displacement gradients, and shares of the stiffness from none to all."""
    torch.manual_seed(0)
    gradient = 0.25 * torch.randn(40, 3, 3, dtype=torch.float64)
    return gradient, torch.linspace(1.0e-4, 1.0, 40, dtype=torch.float64)


def test_whole_rubber_is_the_material_of_the_project() -> None:
    law = CrackedRubber(YEOH)
    gradient = torch.tensor(
        [[[0.4, 0.1, 0.0], [0.0, -0.15, 0.0], [0.05, 0.0, -0.14]]], dtype=torch.float64
    )
    whole = torch.ones(1, dtype=torch.float64)
    f = ONE + gradient
    stress, tangent = law.stress(gradient, whole, with_tangent=True)
    # But for the little stiffness that always stays.
    torch.testing.assert_close(stress, first_piola(f, YEOH), rtol=0.0, atol=1.0e-4)
    assert tangent is not None
    torch.testing.assert_close(
        tangent, consistent_tangent(f, YEOH), rtol=0.0, atol=1.0e-4
    )
    torch.testing.assert_close(
        law.energy(gradient, whole).stored_mpa,
        energy_density(f, YEOH),
        rtol=1.0e-5,
        atol=0.0,
    )


def test_the_stress_is_the_slope_of_the_energy_and_the_tangent_that_of_the_stress(
    stretched: tuple[torch.Tensor, torch.Tensor],
) -> None:
    law = CrackedRubber(YEOH)
    gradient, left = stretched
    moving = gradient.clone().requires_grad_()
    found = law.energy(moving, left)
    assert found.admissible
    (slope,) = torch.autograd.grad(found.stored_mpa.sum(), moving)
    stress, tangent = law.stress(gradient, left, with_tangent=True)
    torch.testing.assert_close(slope, stress, rtol=1.0e-10, atol=1.0e-10)
    assert tangent is not None
    for k in range(3):
        for m in range(3):
            step = torch.zeros(3, 3, dtype=torch.float64)
            step[k, m] = 1.0e-6
            after, _ = law.stress(gradient + step, left, with_tangent=False)
            before, _ = law.stress(gradient - step, left, with_tangent=False)
            torch.testing.assert_close(
                (after - before) / 2.0e-6, tangent[..., k, m], rtol=1.0e-5, atol=1.0e-5
            )


def test_what_opens_a_crack_is_what_the_energy_falls_by(
    stretched: tuple[torch.Tensor, torch.Tensor],
) -> None:
    law = CrackedRubber(YEOH)
    gradient, left = stretched
    # Places that grow in volume. Pressure would not count.
    trace = gradient.diagonal(dim1=-2, dim2=-1).sum(-1)
    gradient = gradient + (0.1 + trace.clamp_max(0.0).abs())[:, None, None] * ONE
    share = left.clone().requires_grad_()
    found = law.energy(gradient, share)
    assert found.admissible
    (slope,) = torch.autograd.grad(found.stored_mpa.sum(), share)
    torch.testing.assert_close(
        found.opening_mpa.detach(), slope.clamp_min(0.0), rtol=1.0e-9, atol=1.0e-9
    )
    squeezed = law.energy(-0.1 * ONE[None], torch.ones(1, dtype=torch.float64))
    assert float(squeezed.opening_mpa) < 1.0e-9 < float(squeezed.stored_mpa)


def test_only_whole_rubber_can_not_turn_inside_out() -> None:
    law = CrackedRubber(YEOH)
    turned = torch.diag(torch.tensor([-1.5, 0.0, 0.0], dtype=torch.float64))[None]
    assert not law.energy(turned, torch.ones(1, dtype=torch.float64)).admissible
    broken = torch.full((1,), 1.0e-3, dtype=torch.float64)
    assert law.energy(turned, broken).admissible
    # It opens to many times its length for next to nothing.
    wide = torch.diag(torch.tensor([9.0, 0.0, 0.0], dtype=torch.float64))[None]
    pull, _ = law.stress(wide, broken, with_tangent=False)
    assert float(pull.abs().max()) < 0.05
