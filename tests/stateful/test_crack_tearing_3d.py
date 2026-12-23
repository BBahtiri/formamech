"""Following a tear through rubber: a stretched strip whose tear energy is known exactly."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.contracts.convergence import SolveStatus, StopCause
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.geometry.refinement_3d import refine_with_parents
from piginot.physics import energy_density
from piginot.stateful.crack_models import CrackLaw, CrackModel
from piginot.stateful.crack_path_3d import CrackGrowthConfig
from piginot.stateful.crack_rubber import CrackedRubber
from piginot.stateful.crack_tearing_3d import TearingBody3D, TearPath3D

#: Shear modulus 1 MPa, Poisson's ratio 0.49.
RUBBER = MaterialSpec(
    name="rubber",
    model="yeoh",
    properties={
        "c10": CanonicalQuantity(0.5, Unit.MPA),
        "c20": CanonicalQuantity(0.0, Unit.MPA),
        "c30": CanonicalQuantity(0.0, Unit.MPA),
        "bulk_modulus": CanonicalQuantity(49.67, Unit.MPA),
    },
)
#: Half of a strip that is cut along ``y = 0`` for the first millimetre.
STRIP = make_brick_tet4_mesh(3.0, 1.0, 0.1, 30, 10, 1)
CUT_MM, THICK_MM, LENGTH_MM, STRETCH = 1.0, 0.1, 0.3, 1.5


def _held(
    face: str, axes: str = "xyz", values: Sequence[float] | None = None
) -> DirichletBC3D:
    return DirichletBC3D(face, (face,), tuple(axes), tuple(values or [0.0] * len(axes)))


def _energy_of_even_strip(stretch: float) -> float:
    """Energy density (MPa) of the strip far from the cut, free to get thinner."""

    def energy(thin: float) -> float:
        f = torch.diag(torch.tensor([1.0, stretch, thin], dtype=torch.float64))
        return float(energy_density(f[None], RUBBER)[0])

    return float(minimize_scalar(energy, bounds=(0.3, 1.1), method="bounded").fun)


#: The strip tears at just that stretch (Rivlin and Thomas, *J. Polym. Sci.* 10, 1953).
TEAR_ENERGY = 2.0 * _energy_of_even_strip(STRETCH)


def _strip() -> TearingBody3D:
    return TearingBody3D(
        STRIP,
        CrackedRubber(RUBBER),
        CrackLaw(3.0, 0.3, TEAR_ENERGY, LENGTH_MM, CrackModel.AT1),
        dirichlet_bcs=[
            _held("y_min", "y"),
            _held("z_min", "z"),
            _held("y_max", "xy", [0.0, STRETCH - 1.0]),
        ],
    )


def _cut() -> np.ndarray:
    at = np.asarray(STRIP.nodes)
    return ((at[:, 1] < 0.11) & (at[:, 0] <= CUT_MM + 1.0e-9)).astype(float)


@pytest.fixture(scope="module")
def torn() -> TearPath3D:
    path = TearPath3D(
        _strip(),
        CrackGrowthConfig(damage_tolerance=5.0e-3, softening_per_step=0.1),
        cracked=_cut(),
    )
    # Two length scales, on half of the strip.
    enough = 2.0 * LENGTH_MM * THICK_MM * 0.5 * TEAR_ENERGY
    while path.advance():
        if path.points[-1].crack_energy_n_mm > enough:
            break
    return path


def test_a_strip_tears_at_the_stretch_that_its_energy_pays_for(
    torn: TearPath3D,
) -> None:
    last = torn.points[-1]
    assert last.crack_area_mm2 > LENGTH_MM * THICK_MM
    stretch = 1.0 + (STRETCH - 1.0) * last.load_factor
    pays = 2.0 * _energy_of_even_strip(stretch) / TEAR_ENERGY
    # The elements make a crack a little dearer than its toughness.
    assert 0.93 < pays < 1.12


def test_the_load_goes_up_before_the_tear_and_no_energy_is_lost(
    torn: TearPath3D,
) -> None:
    points = torn.points
    still = [p for p in points if p.turns == 0]
    assert len(still) >= 2 and still == points[: len(still)]
    assert all(p.crack_energy_n_mm == 0.0 for p in still)
    loads = [p.load_factor for p in still]
    assert loads == sorted(loads)
    taken = [p.crack_energy_n_mm for p in points[len(still) :]]
    assert taken == sorted(taken) and taken[0] > 0.0
    report = torn.report()
    assert report.energy_balance_error_rel is not None
    assert report.energy_balance_error_rel < 0.01


def test_what_there_is_to_see_fits_the_mesh(torn: TearPath3D) -> None:
    state = torn.state()
    assert state.displacement_mm.shape == (len(STRIP.nodes), 3)
    top = np.asarray(STRIP.nodes)[:, 1] > 0.99
    moved = (STRETCH - 1.0) * torn.points[-1].load_factor
    np.testing.assert_allclose(state.displacement_mm[top, 1], moved)
    assert len(state.von_mises_mpa) == len(STRIP.cells)
    assert np.all(state.opening_mpa >= 0.0) and state.min_det_f > 0.0
    with pytest.raises(ValueError, match="loads of the path"):
        torn.state(0.5)


def test_the_displacement_stays_the_same_field_on_a_finer_mesh(
    torn: TearPath3D,
) -> None:
    path = TearPath3D(_strip(), cracked=_cut())
    path.damage, path.displacement = torn.damage, torn.displacement
    before = path.body.elastic_energy(path.displacement, 0.0 * path.damage)[0]
    finer, parents = refine_with_parents(
        STRIP, lambda at: np.where(at[:, 0] > 2.0, 0.08, 1.0)
    )
    body = TearingBody3D(
        finer,
        path.body.rubber,
        path.body.law,
        dirichlet_bcs=[_held("y_min", "y"), _held("y_max", "y", [0.5])],
    )
    path.move_to(body, parents)
    after = body.elastic_energy(path.displacement, 0.0 * path.damage)[0]
    assert len(finer.nodes) > len(STRIP.nodes)
    assert after == pytest.approx(before, rel=2.0e-3)


def test_a_whole_part_moves_as_the_solver_of_the_project_says() -> None:
    supports = [_held("x_min")]
    loads = [TractionBC3D("pull", ("x_max",), (0.3, 0.0, 0.2))]
    body = TearingBody3D(
        make_brick_tet4_mesh(4.0, 1.0, 1.0, 4, 1, 1),
        CrackedRubber(RUBBER),
        CrackLaw(3.0, 0.3, 5.0, 0.5, CrackModel.AT1),
        dirichlet_bcs=supports,
        traction_bcs=loads,
    )
    u, off = body.equilibrium(
        np.zeros(3 * len(body.curved_nodes)),
        np.zeros(len(body.nodes)),
        1.0,
        tolerance=1.0e-8,
        corrections=30,
    )
    assert off < 1.0e-8
    other = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="bar",
            mesh=make_brick_tet10_mesh(4.0, 1.0, 1.0, 4, 1, 1),
            material=RUBBER,
            dirichlet_bcs=tuple(supports),
            traction_bcs=tuple(loads),
        )
    )
    most = np.max(np.linalg.norm(np.asarray(other.nodal_displacement), axis=1))
    assert np.max(np.linalg.norm(u.reshape(-1, 3), axis=1)) == pytest.approx(
        most, rel=1.0e-4
    )


def test_a_path_that_can_not_start_says_why() -> None:
    whole = TearingBody3D(
        STRIP,
        CrackedRubber(RUBBER),
        CrackLaw(3.0, 0.3, TEAR_ENERGY, LENGTH_MM, CrackModel.AT1),
        dirichlet_bcs=[_held("y_min", "y"), _held("y_max", "y", [0.5])],
        intact=np.ones(len(STRIP.nodes), dtype=bool),
    )
    path = TearPath3D(whole)
    assert not path.advance()
    assert path.report().status is not SolveStatus.CONVERGED
    assert path.report().stopped_by is StopCause.REFUSED
    with pytest.raises(ValueError, match="either loads or supports that move"):
        TearingBody3D(
            STRIP, whole.rubber, whole.law, dirichlet_bcs=[_held("y_min", "y")]
        )
