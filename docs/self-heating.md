# Cyclic self-heating and the energy-balance audit

A rubber or polymer part under cyclic load does not return all the work put into it. The rest is
dissipated, becomes heat, and warms the part. Because the relaxation of these materials speeds up when they
are warm, the heat feeds back on the next cycle. FormaMech follows this loop for a finite-strain
generalized-Maxwell part and checks two energy accounts along the way: the mechanical one (work in, energy
stored, energy dissipated) and the thermal one (heat released, heat stored, heat lost to the air).

> **Epistemic scope (ASME V&V 10):** everything on this page is numerical verification against the discrete
> model: the accounts close and the second law holds for the model that is solved. It says nothing about how
> well that model describes a real elastomer. The result is `UNVALIDATED` until calibrated parameters and
> held-back tests say otherwise.

## 1. What you get

| Piece | Where | What it does |
| --- | --- | --- |
| Energy audit | `piginot.stateful.energy_audit` | Records, step by step, the external work, the stored free energy and the dissipation of any stateful law, and checks that they balance. Works at one material point (`audit_material_path`) or fed by an FEM stepper (`EnergyLedgerBuilder`). |
| Temperature-dependent relaxation | `GeneralizedMaxwellConfig(activation_temperature_k=...)` | Arrhenius shift of every relaxation time with the temperature the law is given. Zero (the default) leaves the law, its tangent and its configuration hash exactly as they were. |
| Coupled solver | `piginot.fem.self_heating_3d` | Drives the part through a cyclic displacement, turns each step's dissipation at each Gauss point into a heat source, solves transient conduction with convection, and passes the temperature back to the law. |
| Capability | `multiphysics.solve_cyclic_self_heating_3d` | The same solver for agents, the command line and the Workbench Analysis page, on the project's own mesh. |

## 2. Run it

```python
from piginot.harness import FormaMechAgentHarness, HarnessBudget

h = FormaMechAgentHarness("./study", budget=HarnessBudget(max_fem_solves=16))
h.invoke("cad.generate_sample_3d", {"workspace_dir": "study_3d", "template": "box"})
env = h.invoke(
    "multiphysics.solve_cyclic_self_heating_3d",
    {
        "workspace_dir": "study_3d",
        "peak_strain": 0.10,
        "frequency_hz": 1.0,
        "cycles": 4,
        "steps_per_cycle": 32,
        "activation_temperature_k": 6000.0,
    },
)
print(env.result["peak_temperature_rise_k"], env.result["energy_audit"]["passed"])
```

The min face along `axis` is clamped and the max face is driven. `waveform="pulsating"` goes 0, peak, 0 in
each cycle; `"reversed"` is a sine. The budget is charged one solve per load cycle. The Analysis page lists it
as **Cyclic self-heating** and shows the hysteresis loop (force against displacement), the temperature history,
the energy per cycle and how much each relaxation level dissipates, next to the temperature field on the part
(`nodal_temperature_rise_k` in the results viewer).

Units are millimetres, newtons and megapascals, so energies are in millijoules. Thermal conductivity is in
W/(mm K), density in t/mm³ and specific heat in mJ/(t K). The defaults describe a generic soft polymer and are
not a calibrated material.

**Other strains and frequencies.** Each run answers for one peak strain and one frequency.
`surrogate.map_self_heating_3d` makes a map of both from a few dozen runs, with an error band, and from then
on `surrogate.predict_self_heating_3d` says in about a second how warm any load in between makes the part, and
how far it can be stretched without getting too warm: [Try other loads without a solve](quick-answers.md#how-warm-it-gets).

## 3. The two energy accounts

**Mechanical.** For each step, the external work `W` is compared with the change in stored free energy `ΔΨ`
plus the dissipation `D` the law reports. The audit reports the residual `W − ΔΨ − D`, the dissipation per
step and per relaxation level, the sums per load cycle, and these checks:

- *Second law:* no step reports negative dissipation.
- *Closure:* `|Σ(W − ΔΨ − D)|` is at most 10 % of the total dissipation (the limit is a parameter).
- *Closed-cycle work:* for a load that returns to its start from the virgin state, `W_cycle = Ψ_end + ΣD ≥ 0`.

The residual is the numerical dissipation of the time-stepping scheme and it is first order in the step: it
halves when the step halves. On a pulsating cycle of a two-branch law (relaxation times 0.5 s and 5 s) the
closure error against the dissipation was 0.226, 0.106, 0.051, 0.025 and 0.012 for 10, 20, 40, 80 and 160 steps
per cycle. A step that is too coarse for the fastest relaxation time therefore fails the audit instead of
passing silently, and the capability tells you to raise `steps_per_cycle`.

Two work measures are recorded for every step: the trapezoid work `½(f_old + f_new)·Δu`, which the verdict
uses, and the implicit end-point work `f_new·Δu`. They differ by `½ ΔP:ΔF`, which is first order in the step,
so a sign test on the end-point residual needs the law's end-point dissipation. The law reports the dissipation
of the discrete-gradient (midpoint) scheme, so the residual with the end-point work is not one-signed.

**Thermal.** The dissipation of each step is released as heat, `heat_fraction` of it (default 1), with the same
quadrature the mechanics uses, so the total released equals the total dissipated. Backward Euler conduction
then gives: heat released = heat stored + heat lost by convection, to the linear solver tolerance (about
`1e-11` relative in the tests). The heat capacity and the source are lumped so that the temperature stays
between its physical bounds on coarse meshes; a consistent capacity matrix puts nodes below the ambient
temperature in a boundary layer thinner than an element.

Also reported: the adiabatic temperature rise per cycle (what the part would gain with no heat leaving it, a
cheap upper bound and a useful number for choosing a frequency), and the entropy production `∫ D/θ dV`.

## 4. Using the audit with your own law

`audit_material_path(model, f_path, dt)` runs any `ConstitutiveModel` through a deformation path at one
material point and returns an `EnergyLedger`. It needs only stress, free energy and dissipation, so it applies
to laws with several levels of internal variables as well. If the law fills the optional
`MaterialUpdate.dissipation_by_level`, the ledger and the per-cycle summaries carry the dissipation of each
level; `GeneralizedMaxwellViscoelastic` does so for each branch. To audit a step-by-step driver that is not a
material point, feed an `EnergyLedgerBuilder` the work, free energy and dissipation of each step, or pass a
`step_observer` to `solve_incremental_fem_3d_trajectory` (or `record_energy=True`). Without these arguments the
stepper behaves and hashes exactly as before.

## 5. Limits

- The coupling is staggered and lagged by one step: a step's law sees the temperature at the end of the
  previous step. The error shrinks with the step like the energy closure does.
- There is no thermoelastic (Gough–Joule) coupling and no thermal expansion. Dissipation is the only heat
  source.
- Only the generalized-Maxwell law depends on temperature. The neural GSM law and the J2 plasticity laws
  ignore it, so heating does not feed back for them. Heat from plasticity is a natural next step.
- The free energy does not depend on temperature, so the entropy production reported is the dissipative part
  only.
- The cycles are resolved one by one, capped at 12 per call. Thousands of cycles need a cycle-jump method,
  which this does not provide. The adiabatic rise per cycle is the number to extrapolate from.
- Meshes must be in millimetres and the axis must have flat end faces to clamp and drive.
- Agreement here is numerical. A real elastomer needs calibrated Prony and Arrhenius parameters and
  held-back tests (see [Real-world validation](real-world-validation.md)).

See also: [Workbench](workbench.md), [Limitations](limitations.md), [3D CAD and nonlinear FEM](workflow_3d.md).
