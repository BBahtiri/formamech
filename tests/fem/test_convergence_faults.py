"""Every nonlinear solver, driven into both ways it can fail.

One small problem per solver, solved once as it should be, once with too few iterations
and once with a load it can not carry. In no case may the result look like a solution:
its flag, its report and its document have to say the same thing, with the right code.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from piginot.contracts import (
    CanonicalQuantity,
    ConvergenceReport,
    MaterialSpec,
    SolveStatus,
    StopCause,
    Unit,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    ScikitFemBackend3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.buckling_3d import (
    RiksConfig,
    RiksSolverState,
    solve_riks_continuation,
)
from piginot.fem.contact_3d import RigidSphereIndenter3D, solve_3d_assembly_and_contact
from piginot.fem.diff_contact_3d import (
    RigidSdfIndenter3D,
    SdfPrimitiveKind,
    solve_3d_sdf_contact,
)
from piginot.fem.electro_thermal_3d import (
    ElectroThermalMaterialSpec,
    solve_3d_electro_thermal_mechanical,
)
from piginot.fem.follower_3d import FollowerPressureBC3D, solve_3d_follower_pressure
from piginot.fem.gpu_assembly_3d import TorchGpuFemBackend3D
from piginot.fem.ipc_contact_3d import (
    IpcContact3DConfig,
    solve_ipc_deformable_contact_3d,
)
from piginot.fem.nonlinear_dynamics_3d import (
    NonlinearDynamics3DConfig,
    solve_3d_nonlinear_dynamics,
)
from piginot.fem.self_heating_3d import CyclicLoadSpec, solve_cyclic_self_heating_3d
from piginot.fem.tendon_3d import (
    CosseratBackboneSpec,
    TendonRoute3D,
    solve_3d_tendon_continuum_backbone,
    solve_3d_tendon_solid,
)
from piginot.fem.thermo_mechanical_3d import (
    TemperatureBC3D,
    ThermalMaterialSpec,
    solve_3d_thermo_mechanical,
)
from piginot.fem.visco_hysteresis_3d import (
    ViscoHysteresis3DConfig,
    solve_3d_visco_hysteresis,
)
from piginot.geometry import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.serving.snap import OperatorTargetProposer, SnapSolverConfig
from piginot.stateful import GeneralizedMaxwellConfig, MaxwellBranch
from piginot.stateful.fatigue_fracture import (
    PhaseFieldConfig,
    solve_phase_field_fracture,
)
from piginot.stateful.fem_stepper_3d import (
    LoadStep3D,
    solve_incremental_fem_3d_trajectory,
)
from piginot.stateful.j2_advanced import (
    FiniteStrainJ2Config,
    FiniteStrainJ2Plasticity,
)

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


@dataclass(frozen=True)
class Outcome:
    converged: bool
    report: ConvergenceReport | None
    document: Mapping[str, Any] | None  # None where the solver has no document


@dataclass(frozen=True)
class Fault:
    """How a problem is spoilt: a cap on the iterations, or a load too large to carry."""

    name: str
    iterations: int
    overload: bool


SOUND = Fault("sound", 40, False)
TOO_FEW_ITERATIONS = Fault("max_iter", 1, False)
OVERLOAD = Fault("diverged", 40, True)


def _material(e_mpa: float = 2.0, nu: float = 0.3) -> MaterialSpec:
    return MaterialSpec(
        name="fault",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def _bar(ny: int = 1) -> CanonicalMesh3D:
    return make_brick_tet4_mesh(4.0, 2.0, 2.0, nx=2, ny=ny, nz=1)


CLAMP = DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))


def _squeeze(fault: Fault) -> DirichletBC3D:
    """Push the free end in; by more than the bar is long, no element survives it.

    The end is held sideways: a bar that is free to turn evades the load instead.
    """
    return DirichletBC3D(
        "push",
        ("x_max",),
        ("x", "y", "z"),
        (-9.0 if fault.overload else -0.4, 0.0, 0.0),
    )


def _static(backend: Any, fault: Fault) -> Outcome:
    res = backend.solve(
        FemRequest3D(
            request_id="fault",
            mesh=_bar(),
            material=_material(),
            dirichlet_bcs=(CLAMP, _squeeze(fault)),
            load_steps=1,
            max_newton_iterations=fault.iterations,
            solver_tolerance=1.0e-8,
        )
    )
    return Outcome(res.converged, res.convergence, res.summary_document())


def _torch(fault: Fault) -> Outcome:
    return _static(TorchFemBackend3D(), fault)


def _snap(fault: Fault) -> Outcome:
    """The same Newton with a proposed starting point, here a wrong one."""
    res = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="fault",
            mesh=_bar(),
            material=_material(),
            dirichlet_bcs=(CLAMP, _squeeze(fault)),
            load_steps=1,
            solver_tolerance=1.0e-8,
        ),
        snap_proposer=OperatorTargetProposer(
            target=lambda factor: np.zeros(3 * len(_bar().nodes)), proposer_id="zero"
        ),
        snap_config=SnapSolverConfig(
            max_cycles=fault.iterations, solver_tolerance=1.0e-8
        ),
    )
    return Outcome(res.converged, res.convergence, res.summary_document())


def _skfem(fault: Fault) -> Outcome:
    return _static(ScikitFemBackend3D(), fault)


def _gpu_assembly(fault: Fault) -> Outcome:
    return _static(TorchGpuFemBackend3D(device="cpu"), fault)


def _follower(fault: Fault) -> Outcome:
    res = solve_3d_follower_pressure(
        _bar(),
        _material(),
        dirichlet_bcs=(CLAMP, _squeeze(fault)),
        follower_bcs=(FollowerPressureBC3D("p", ("z_max",), 0.02),),
        load_steps=1,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(res.converged, res.convergence, res.summary_document())


def _tendon_solid(fault: Fault) -> Outcome:
    mesh = _bar()
    top = [i for i, (_, y, z) in enumerate(mesh.nodes) if y == 0.0 and z == 2.0]
    route = tuple(sorted(top, key=lambda i: mesh.nodes[i][0]))
    res = solve_3d_tendon_solid(
        mesh,
        _material(),
        dirichlet_bcs=(CLAMP, _squeeze(fault)),
        tendons=(TendonRoute3D("t", route, 0.1),),
        load_steps=1,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(res.converged, res.convergence, res.summary_document())


def _cosserat(fault: Fault) -> Outcome:
    res = solve_3d_tendon_continuum_backbone(
        CosseratBackboneSpec(
            length_mm=60.0,
            num_disks=3,
            youngs_modulus_mpa=55_000.0,
            poisson_ratio=0.33,
            outer_radius_mm=1.1,
        ),
        (5.0e4 if fault.overload else 5.0, 0.0, 0.0, 0.0),
        max_iterations=fault.iterations,
        tolerance=1.0e-8,
    )
    return Outcome(res.converged, res.convergence, res.summary_document())


def _thermo(fault: Fault) -> Outcome:
    res = solve_3d_thermo_mechanical(
        _bar(),
        _material(),
        ThermalMaterialSpec(
            conductivity_w_per_mm_k=0.05,
            density_t_per_mm3=7.8e-9,
            specific_heat_mj_per_t_k=5.0e8,
            thermal_expansion_per_k=1.0e-2 if fault.overload else 1.0e-5,
            reference_temp_k=293.15,
        ),
        dirichlet_bcs=(CLAMP,),
        temperature_bcs=(
            TemperatureBC3D("cold", ("x_min",), 293.15),
            TemperatureBC3D("hot", ("x_max",), 5000.0 if fault.overload else 393.15),
        ),
        load_steps=1,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(res.converged, res.convergence, res.document())


def _electro_thermal(fault: Fault) -> Outcome:
    res = solve_3d_electro_thermal_mechanical(
        _bar(),
        (
            ElectroThermalMaterialSpec(
                part_id="bar",
                conductivity_xyz_w_per_mm_k=(0.4, 0.4, 0.4),
                volumetric_heat_capacity_j_per_mm3_k=3.6e-3,
                thermal_expansion_per_k=1.0e-5,
                reference_temp_k=293.15,
                mechanical=_material(),
            ),
        ),
        dirichlet_bcs=(CLAMP, _squeeze(fault)),
        temperature_bcs=(TemperatureBC3D("t", ("x_min",), 293.15),),
        load_steps=1,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(res.converged, res.convergence, res.document())


def _visco(fault: Fault) -> Outcome:
    res = solve_3d_visco_hysteresis(
        _bar(),
        _material(),
        dirichlet_bcs=(CLAMP,),
        load_history=(0.0, 1.0),
        config=ViscoHysteresis3DConfig(max_newton_iterations=fault.iterations),
        traction_bcs=(
            TractionBC3D(
                "t", ("x_max",), (-4.0e4 if fault.overload else -0.05, 0.0, 0.0)
            ),
        ),
    )
    return Outcome(res.converged, res.convergence, res.document())


def _dynamics(fault: Fault) -> Outcome:
    res = solve_3d_nonlinear_dynamics(
        _bar(),
        _material(),
        dirichlet_bcs=(CLAMP,),
        config=NonlinearDynamics3DConfig(
            dt_s=1.0e-3,
            num_steps=2,
            density_t_per_mm3=1.0e-6,
            max_newton_iterations=fault.iterations,
        ),
        traction_bcs=(
            TractionBC3D(
                "t", ("x_max",), (-4.0e4 if fault.overload else -0.05, 0.0, 0.0)
            ),
        ),
    )
    return Outcome(res.converged, res.convergence, res.document())


def _sdf_contact(fault: Fault) -> Outcome:
    res = solve_3d_sdf_contact(
        _bar(ny=2),  # with a node under the ball
        _material(),
        dirichlet_bcs=(CLAMP, _squeeze(fault)),
        indenter=RigidSdfIndenter3D(
            name="ball",
            kind=SdfPrimitiveKind.SPHERE,
            contact_face_tags=("z_max",),
            initial_center_mm=(2.0, 1.0, 5.0),
            center_mm=(2.0, 1.0, 4.9),
            radius_mm=3.0,
            penalty_mpa_per_mm=20.0,
        ),
        load_steps=1,
        penetration_tol_mm=2.0e-3,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(res.converged, res.convergence, res.summary_document())


def _assembly_contact(fault: Fault) -> Outcome:
    clamp, push = (
        replace(bc, face_tags=tuple(f"bar:{t}" for t in bc.face_tags))
        for bc in (CLAMP, _squeeze(fault))
    )
    res = solve_3d_assembly_and_contact(
        merge_3d_parts([("bar", _bar(ny=2), _material())]),
        dirichlet_bcs=(clamp, push),
        indenter=RigidSphereIndenter3D(
            name="ball",
            contact_face_tags=("bar:z_max",),
            initial_center_mm=(2.0, 1.0, 5.0),
            center_mm=(2.0, 1.0, 4.9),
            radius_mm=3.0,
            penalty_mpa_per_mm=20.0,
        ),
        load_steps=1,
        penetration_tol_mm=2.0e-3,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(res.converged, res.convergence, res.document())


def _ipc_contact(fault: Fault) -> Outcome:
    res = solve_ipc_deformable_contact_3d(
        _bar(),
        material=_material(),
        dirichlet_bcs=(CLAMP, _squeeze(fault)),
        config=IpcContact3DConfig(
            load_steps=1,
            max_newton_iterations=fault.iterations,
            enable_self_contact=False,
            max_step_parts=1,
        ),
    )
    return Outcome(res.converged, res.convergence, res.document())


def _riks(fault: Fault) -> Outcome:
    def cubic_spring(u: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Softens like a shallow arch; the overloaded one has no force at all."""
        force = u**3 - 1.8 * u**2 + 0.96 * u
        slope = np.diag(3.0 * u**2 - 3.6 * u + 0.96)
        if fault.overload and u[0] != 0.0:
            force = np.full_like(force, np.nan)
        return force, slope

    res = solve_riks_continuation(
        cubic_spring,
        n_free=1,
        f_ref=np.array([1.0]),
        config=RiksConfig(
            arc_length=0.2,
            max_steps=4,
            max_newton_iters=fault.iterations,
            min_arc_length=0.05,
            tolerance=1.0e-9,
        ),
    )
    return Outcome(
        res.state is RiksSolverState.CONVERGED, res.convergence, res.document()
    )


def _plasticity(fault: Fault) -> Outcome:
    traj = solve_incremental_fem_3d_trajectory(
        _bar(),
        FiniteStrainJ2Plasticity(
            FiniteStrainJ2Config(
                youngs_modulus_mpa=20_000.0,
                poisson_ratio=0.3,
                yield_stress_mpa=250.0,
                linear_hardening_mpa=800.0,
            )
        ),
        [
            LoadStep3D(
                step_index=0,
                time_s=0.1,
                dt_s=0.1,
                dirichlet_bcs=(CLAMP, _squeeze(fault)),
            )
        ],
        solver_tolerance=1.0e-5,
        max_newton_iterations=fault.iterations,
    )
    return Outcome(traj.converged, traj.convergence, traj.document())


def _self_heating(fault: Fault) -> Outcome:
    res = solve_cyclic_self_heating_3d(
        _bar(),
        GeneralizedMaxwellConfig(
            equilibrium_modulus_mpa=3.0,
            poisson_ratio=0.4,
            branches=(MaxwellBranch(stiffness_ratio=1.0, relaxation_time=0.5),),
        ),
        CyclicLoadSpec(
            axis="x",
            peak_strain=0.3,
            frequency_hz=1.0,
            cycles=1,
            steps_per_cycle=4,
            waveform="reversed",
        ),
        # The solver has no iteration argument: a tolerance below rounding stalls it.
        solver_tolerance=1.0e-7 if fault is SOUND else 1.0e-30,
    )
    return Outcome(res.converged, res.convergence, res.document())


def _phase_field(fault: Fault) -> Outcome:
    res = solve_phase_field_fracture(
        _bar(),
        dirichlet_bcs=(CLAMP, DirichletBC3D("pull", ("x_max",), ("x",), (0.02,))),
        config=PhaseFieldConfig(
            load_steps=2,
            staggered_iters=400 if fault is SOUND else 1,
        ),
    )
    return Outcome(res.converged, res.convergence, res.document())


SOLVERS: dict[str, Callable[[Fault], Outcome]] = {
    "torch": _torch,
    "snap": _snap,
    "skfem": _skfem,
    "gpu_assembly": _gpu_assembly,
    "follower": _follower,
    "tendon_solid": _tendon_solid,
    "cosserat": _cosserat,
    "thermo": _thermo,
    "electro_thermal": _electro_thermal,
    "visco": _visco,
    "dynamics": _dynamics,
    "sdf_contact": _sdf_contact,
    "assembly_contact": _assembly_contact,
    "ipc_contact": _ipc_contact,
    "riks": _riks,
    "plasticity": _plasticity,
    "self_heating": _self_heating,
    "phase_field": _phase_field,
}
# Solvers without a load that breaks them: they are only driven out of iterations.
NEVER_DIVERGES = {"self_heating", "phase_field"}


# Its load history starts with a step at rest, which is solved and handed back.
SOLVES_A_FIRST_STEP = {"visco"}
# These go on in smaller steps up to the load that no step size gets past, and hand
# back the last state they solved.
STEPS_BACK = {"torch", "snap"}


def _expected(
    solver: str, status: SolveStatus, code: str, solved_in_part: set[str]
) -> tuple[SolveStatus, str]:
    if solver in solved_in_part:
        return SolveStatus.PARTIAL_LOAD_PATH, "LOAD_PATH_INCOMPLETE"
    return status, code


def _checked(outcome: Outcome) -> ConvergenceReport:
    """The flag, the report and the document agree, and the document is plain JSON."""
    report = outcome.report
    assert report is not None, "the solver did not report how it ended"
    assert report.converged is outcome.converged
    assert outcome.document is not None
    doc = json.loads(json.dumps(outcome.document["convergence"], allow_nan=False))
    assert doc["converged"] is outcome.converged
    assert doc["error_code"] == report.error_code
    assert doc["increments"]["iterations"], "no increment was recorded"
    return report


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_sound_problem_is_reported_as_solved(solver: str) -> None:
    report = _checked(SOLVERS[solver](SOUND))
    assert report.converged, report.reason
    assert report.error_code is None
    assert report.last_converged_load_factor == pytest.approx(1.0)
    # Residuals are over their tolerance, so the last one says "solved" by itself.
    assert all(i.residuals[-1] <= 1.0 for i in report.increments if i.residuals)


@pytest.mark.parametrize("solver", SOLVERS)
def test_running_out_of_iterations_is_reported(solver: str) -> None:
    report = _checked(SOLVERS[solver](TOO_FEW_ITERATIONS))
    assert not report.converged
    assert report.stopped_by is StopCause.MAX_ITER, report.reason
    assert (report.status, report.error_code) == _expected(
        solver,
        SolveStatus.STALLED_MAX_ITER,
        "NONLINEAR_MAX_ITER",
        SOLVES_A_FIRST_STEP,
    )
    assert report.reason not in ("", "converged")


@pytest.mark.parametrize("solver", [s for s in SOLVERS if s not in NEVER_DIVERGES])
def test_breaking_down_is_reported(solver: str) -> None:
    report = _checked(SOLVERS[solver](OVERLOAD))
    assert not report.converged
    assert report.stopped_by is StopCause.DIVERGED, report.reason
    assert (report.status, report.error_code) == _expected(
        solver,
        SolveStatus.DIVERGED,
        "NONLINEAR_DIVERGED",
        SOLVES_A_FIRST_STEP | STEPS_BACK,
    )
    assert report.reason not in ("", "converged")


def test_contact_that_still_penetrates_is_not_a_solution() -> None:
    """The contact loop ran out while the ball was still inside the body."""

    def press(contact_iterations: int) -> Any:
        return solve_3d_sdf_contact(
            _bar(ny=2),
            _material(),
            dirichlet_bcs=(
                DirichletBC3D("base", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            indenter=RigidSdfIndenter3D(
                name="ball",
                kind=SdfPrimitiveKind.SPHERE,
                contact_face_tags=("z_max",),
                initial_center_mm=(2.0, 1.0, 5.0),
                center_mm=(2.0, 1.0, 4.8),
                radius_mm=3.0,
                penalty_mpa_per_mm=1.0,
            ),
            load_steps=1,
            penetration_tol_mm=1.0e-3,
            max_al_iterations=contact_iterations,
        )

    short, enough = press(1), press(60)
    assert enough.converged and enough.max_penetration_mm <= 1.0e-3
    assert not short.converged and "still penetrates" in short.reason
    assert short.convergence.error_code == "NONLINEAR_MAX_ITER"


def _two_blocks(travel_mm: float, **config: Any) -> Any:
    """A rigidly held block comes down on a soft one across a gap of 0.4 mm."""
    low = make_brick_tet4_mesh(2.0, 2.0, 2.0, nx=1, ny=1, nz=1)
    up = replace(
        low, nodes=tuple((x, y, z + 2.4) for x, y, z in low.nodes), metadata={}
    )
    fixed, held = ("low:z_min",), ("up:z_min", "up:z_max")
    return solve_ipc_deformable_contact_3d(
        merge_3d_parts([("low", low, _material()), ("up", up, _material())]),
        dirichlet_bcs=(
            DirichletBC3D("floor", fixed, ("x", "y", "z"), (0.0, 0.0, 0.0)),
            DirichletBC3D("press", held, ("x", "y", "z"), (0.0, 0.0, -travel_mm)),
        ),
        config=IpcContact3DConfig(
            d_hat_mm=0.2, load_steps=1, enable_self_contact=False, **config
        ),
    )


def test_a_motion_that_contact_blocks_is_split_not_cut_short() -> None:
    """One step moves the block through the gap and further: it takes several parts."""
    travel = 0.6
    whole = _two_blocks(travel)
    assert whole.converged, whole.convergence.reason
    assert whole.convergence.status is SolveStatus.CONVERGED_WITH_CUTBACKS
    lowest = float(np.min(whole.nodal_displacement[:, 2]))
    assert lowest == pytest.approx(-travel, abs=1.0e-12)

    # Not allowed to split, it ends part of the way and says how far it got.
    part = _two_blocks(travel, max_step_parts=1)
    assert not part.converged
    assert part.convergence.error_code == "LOAD_PATH_INCOMPLETE"
    reached = part.convergence.last_converged_load_factor
    assert 0.0 < reached < 1.0
    assert float(np.min(part.nodal_displacement[:, 2])) == pytest.approx(
        -travel * reached, rel=1.0e-6
    )
