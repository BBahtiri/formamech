# Did the solve converge?

A nonlinear solve can stop before it has a solution: it runs out of iterations, it blows up, or it
gets part of the way along the load and no further. FormaMech says so in the same words for every
nonlinear 3D solver, says how much of the load was carried, and names the change worth trying.

Converged means that the discrete equations were solved to the solver's tolerance. It does not mean
that the mesh is fine enough or that the model is right ([limitations](limitations.md)).

## What a stopped solve looks like

```bash
formamech agent invoke multiphysics.solve_phase_field_fracture_3d --workspace ./study \
  --args-json '{"staggered_iters": 4}'
```

The call ran, so `ok` stays true and the numbers are kept. The rest of the envelope says that they
are not a full solution:

| Field | In this example |
|---|---|
| `error_code` | `LOAD_PATH_INCOMPLETE` |
| `error_message` | load step 3 of 6 did not settle in 4 passes between displacement and damage |
| `suggested_arguments` | `{"staggered_iters": 8, "resume_from": "phase_field_3d/state-….npz"}` |
| `result.converged` | `false` |
| `result.convergence` | the report below |

The CLI exits with 3, as for a scientific refusal. The session ledger keeps the error code, and a run
that has one never counts as evidence, for example for a step of your robot's status.

| `error_code` | What happened | The numbers |
|---|---|---|
| `NONLINEAR_MAX_ITER` | Out of iterations | Not a solution |
| `NONLINEAR_DIVERGED` | The iteration broke down: a residual that is not a number, a folded element, a line search without a way down | Not a solution |
| `LOAD_PATH_INCOMPLETE` | Some load steps were solved, a later one was not, and the solver went back to the last solved one | The last solved step |
| `SOLVE_REFUSED` | The solver did not start | None |
| `CONVERGENCE_NOT_REPORTED` | A capability that must report convergence did not. A fault in the capability, not in the call | Do not use them |
| `PROBLEM_TOO_LARGE` | More unknowns than the limit of this session (`max_dofs`). Nothing ran, `ok` is false | None |

Where a capability needs a converged solve and has nothing to show without one (the tactile probe,
the arm's backbone), `ok` is false with the same codes.

## The report

`result.convergence` (`piginot.convergence-report-v1`) holds:

| Field | Meaning |
|---|---|
| `status` | `converged`, `converged_with_cutbacks`, `stalled_max_iter`, `diverged`, `partial_load_path` or `refused` |
| `stopped_by`, `reason` | What ended the solve (`max_iter`, `diverged`, `load_limited`, `time_limit`, `refused`), and the same in a sentence |
| `last_converged_load_factor` | The part of the load, or of the simulated time, up to which every step was solved |
| `increments` | One entry per load step: load factor, solved or not, iterations, last residual, cutbacks |
| `residual_history` | The residual at every iteration, divided by the tolerance of its own check, so 1 or less is solved in every solver; `null` is a residual that is not a number. For long runs the last 400 values |
| `irreversibility_violations` | Fracture: places where damage went down. 0 is right |
| `energy_balance_error_rel` | Work put in against energy stored and spent, where the solver tracks both |

These capabilities report it: `fem.solve_3d_solid`, `fem.solve_snap_3d`,
`fem.solve_follower_pressure_3d`, `fem.solve_tendon_continuum_3d`, `fem.solve_visco_hysteresis_3d`,
`fem.solve_sdf_contact_3d`, `fem.solve_post_buckling_3d`, `multiphysics.solve_stateful_j2_3d`,
`multiphysics.solve_transient_dynamics_3d`, `multiphysics.solve_thermo_mechanical_3d`,
`multiphysics.solve_electro_thermal_3d`, `multiphysics.solve_cyclic_self_heating_3d` and
`multiphysics.solve_phase_field_fracture_3d`. In
Python, each 3D solver's result has the same report as `result.convergence`.

## What the static solver does on its own

`fem.solve_3d_solid` halves a load step that fails, up to five times, and goes back to the full step
once that works. If a step still fails, you get the last solved state: `last_converged_load_factor` says
how much of the load it carries, and `stopped_fields_npz` holds its displacement and stress for the
viewer. It is kept apart from the normal result, so no export or later step takes it for a solution.

A part that gives way under its load is the usual reason. `fem.solve_post_buckling_3d` finds that load
and goes past it ([Buckling and snap-through](buckling-and-snap-through.md)).

**Thin and stiff parts.** The internal forces of a 0.2 mm steel sheet add up terms a billion times larger
than their sum, so double precision leaves a residual that a fixed tolerance may never reach. Where the
residual no longer falls and has reached that rounding level, the solve counts as converged. The level is
estimated from the stiffness and the displacement of the part, and `residual_history` is divided by it.

**The load at which a part breaks** has no end to be on the way to: `last_converged_load_factor` is the
highest load solved, as a multiple of yours, and the solve counts as converged once the part has let go of
its load.

**Running out of time.** The [analyses on your part](analyses-on-your-part.md) stop shortly before the time
limit of the call and keep the steps they solved, with `time_limit` in `stopped_by`. The hint then names a
coarser mesh, fewer steps or a longer limit.

**Large meshes.** Beyond 15,000 unknowns the equations are solved with conjugate gradients and algebraic
multigrid, or with GMRES where the system is unsymmetric or the part has passed its buckling load. This
needs the `scale` extra (`pip install 'formamech[scale]'`, part of `all-mit`); without it an incomplete
factorisation is used, which takes more time and memory. A cube with 1.03 million unknowns takes 3
minutes and 5.2 GB on a computer with 4 cores (`scripts/benchmark_million_dof_3d.py`), with 13 to 15
iterations per linear solve, as many as with an eighth of the elements.

## Trying again

`suggested_arguments` holds what to change in the next call: more iterations where they ran out,
smaller load steps where the iteration broke down. It is missing where neither helps, and
`recovery_hint` then says what does (a lower load, a finer mesh).

A fracture run of the built-in brick goes on where it stopped. Each run saves its solved steps
(`result.resume_state`); with `resume_from` the next one starts after them and gives the same curve
as a run that never stopped. The [breaking load of your part](breaking-load.md) starts anew instead. The
file belongs to one problem: another mesh, load or material is
refused. In Python, `save_phase_field_state` and `load_phase_field_state` do the same.

## In the Workbench

A solve without a solution is marked *did not converge* or *solved in part* on its result, in **Jobs**
and in the ledger. The result opens with the reason, how much of the load was solved and the residual
at every iteration, with unsolved load steps grey and dashed. One button runs it again with the
suggested change, and a fracture run continues from its last solved step. Where the solve converged,
the same figures are folded away under *How the solver got there*.

## Your own solver or capability

Record each load step with `ConvergenceRecorder` and put the report on the result:

```python
from piginot.contracts import ConvergenceRecorder, StopCause
```

A capability that solves nonlinear equations declares `NONLINEAR_SOLVE_OUTPUT`
(`piginot.harness.convergence`) as its output schema and returns `converged`, `reason` and
`convergence`. The harness fills in the error code, the hint and the next call from the report.

## What this does not cover

The 2D solvers keep their own flags. External solvers (CalculiX and the others) report converged or
not, without a residual history. In fracture, a bar that snaps within one load step releases its
energy at once, so `energy_balance_error_rel` is large there although every step is solved; smaller
steps show the snap better.
