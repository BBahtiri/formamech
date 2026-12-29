# Requirement contracts

A design brief says how a part is held and loaded. A **requirement contract** says what the part must achieve under
that brief, as measurable windows, and which evidence has to prove each one. An agent, or a person, can only close
the task once the receipts in the project prove every window.

> "The mount must keep a stiffness of 180-220 N/mm, deflect at most 0.4 mm including the held-out loads, and weigh
> under 150 g."

That sentence becomes three windows. FormaMech checks the part, judges each window against the check's receipt and
refuses to close while any window is unproven, naming what is missing and what to run next.

When the CAD file changes, [check the new version](cad-revisions.md) against the same contract.

The contract works everywhere the brief does: the Workbench (Geometry and Certify pages), the command line
(`formamech agent invoke`), the Python harness and any MCP client (through `invoke_capability`, and the
`requirements-to-closed-task` prompt). The capabilities are the same underneath.

| Capability | Cost | What it does |
| --- | --- | --- |
| `cad.set_requirement_contract_3d` | no solve | Writes `requirement_contract_3d.json` beside the brief. |
| `certify.evaluate_contract_3d` | no solve | Judges every window against the saved part check and says what is missing. |
| `certify.close_contract_3d` | no solve | Writes `certification_3d/contract_closure.json`, or refuses with `CONTRACT_NOT_SATISFIED`. |
| `cad.propose_brief_from_text` | no solve | Also returns `proposed_contract`: the windows read from the person's words. |

## 1. What a window can hold

| Quantity | Unit | Where the value comes from | Evidence it accepts |
| --- | --- | --- | --- |
| `stiffness_n_per_mm` | N/mm | Resultant load squared over twice the strain energy, \(|F|^2 / 2U\). For one force on one face this is the force over the face's mean deflection along it. | FEM, FEM_HELD_OUT, CERTIFIED_BOUND |
| `max_displacement_mm` | mm | Largest nodal displacement of the FEM solution. | FEM, FEM_HELD_OUT |
| `peak_von_mises_mpa` | MPa | Largest nodal von Mises stress. A peak at a clamp or loaded-face edge depends on the mesh. | FEM, FEM_HELD_OUT |
| `safety_factor` | - | Allowable stress over the stress the check uses for the safety factor. | FEM, FEM_HELD_OUT |
| `mass_g` | g | Volume of the checked mesh times the brief's density. | FEM |
| `cycles_until_crack` | load cycles | Cycles until a crack starts, from the peak stress of the check and the S-N curve of the brief. Needs `load_cycles` in the brief. | FEM, FEM_HELD_OUT |
| `cycles_to_break` | load cycles | Cycles until the part breaks, from `multiphysics.solve_fatigue_life_3d`. | FEM |
| `breaking_load_factor` | times the load | Load at which the part breaks over the load of the brief, from `multiphysics.solve_phase_field_fracture_3d`. For materials that crack before they yield. | FEM |

Each window has a minimum, a maximum or both. The evidence levels are:

- **FEM**: the exact FEM solve under the briefed load.
- **FEM_HELD_OUT**: every scenario of the check must lie in the window: the briefed load, the load turned up
  (default +10 %) and the load direction turned (default 10°). A value outside the window in any one of them
  makes the window *not met*, and the reason names the scenario.
- **CERTIFIED_BOUND**: the whole Tier 1.25 Prager-Synge interval must lie in the window. Only the stiffness has one,
  because the certificate encloses the strain energy. When the interval crosses a limit, the window is
  **unproven**, not met; a finer mesh narrows the interval.

A contract cannot ask for experimental validation. That is a separate axis that `validate.experimental_vv10` earns
from blind physical tests, and claim levels are computed by the checks, never requested. A contract with such a
field, or an evidence level outside the three above, is refused.

### Until it cracks, until it breaks

*"The bracket has to take one million load cycles, and must not break below three times its load."* These windows hold
the same sentence:

- **`cycles_until_crack`** costs nothing on top of the part check. "At least 1 million" is met when no scenario of the
  check starts a crack earlier. Where the stress is so low that the S-N curve gives no end, the value reads *no limit
  found*.
- **`cycles_to_break`** adds the time in which the crack grows. It counts the solve of the load cycles that is saved in
  the project (`results_3d/fatigue_life.json`), so run that first. When the solve ran out of time, the part takes *at
  least* the cycles that were followed: enough for a minimum below them, and unproven for a higher one.
- **`breaking_load_factor`** counts the saved breaking load (`results_3d/breaking_load.json`). Metals that yield first
  break by a model that is [not verified yet](breaking-load.md#metal-that-yields-before-it-tears), so for them the
  window is unproven, and the next step names the safety factor instead.

A saved solve counts only when it was made for the current part, supports, loads and load cycles, with the material of
the brief, and when its receipt still matches its numbers. A crack that you put into the part for the solve counts with
it: the window then holds for the part that is cracked already. The closure lists the receipts of the solves it rests on.

## 2. How a window is judged

Whether a contract is satisfied is a pure function of saved documents: the contract, the current design brief, the
saved part check (`certification_3d/part_check.json`) and, when a window asks for them, the saved solves of the load
cycles and of the breaking load. Nothing is solved. Each window gets one status:

| Status | Meaning | Next step the result names |
| --- | --- | --- |
| `MET` | The value, every scenario, or the whole certified interval lies in the window. | - |
| `VIOLATED` | A value or the whole interval lies outside the window. | Change the design: `design.reshape_part_3d` when the part is too weak or gives way too far, `design.lighten_part_3d` when it is too heavy, `design.rank_candidates_3d` to compare it with other parts. |
| `UNPROVEN` | A certified interval straddles a limit, or the evidence asked for does not exist on this mesh. | Remesh finer (TET4 for a certified bound) and check again. |
| `MISSING` | No check or solve yet, one of another brief or mesh, a refused check, held-out loads not run, or an edited report. | `certify.check_part_3d`, or the solve that the window needs, with the settings it names. |

The check's receipt is recomputed before anything is read from it, so an edited `part_check.json` proves nothing. A
check of another brief or another mesh is stale. The contract as a whole is `SATISFIED` only when every window is
`MET`.

### The contract follows the load case, not the shape

The contract records a digest of the brief's load case: the supports, the loads, how often they come, the material and
the safety factor target, without face tags or geometry. A redesigned part under the same loads (an adopted candidate, a shape
optimisation) is held to the same contract. A lighter load, a softer material or a removed support changes the
digest: the contract is then blocked until the person confirms it against the new load case. Lowering the load to
make a window pass does not close a task.

### Replacing a contract is recorded

A workspace has one contract. Setting a different one needs `replace: true` and a `change_reason`; the new contract
records the digest of the one it supersedes, its revision number and the reason, and the Workbench shows them. The
MCP prompt tells an agent that only the person may loosen a window.

## 3. Closing the task

`certify.close_contract_3d` evaluates the contract once more. When it is satisfied it writes
`certification_3d/contract_closure.json`: the signed contract, the part-check receipt, the brief digest, the
verification tier and the result of every window, hashed as `closure_sha256`. The closure is a record of that
moment: a later change to the contract, the brief or the check makes it an earlier record, not a current one (the
Workbench shows *closed* only while it still matches).

When the contract is not satisfied the call refuses with `error_code: CONTRACT_NOT_SATISFIED`. The error message
lists every open window with its reason, `recovery_hint` gives the next steps and `allowed_next_actions` the
capabilities to call. The refusal is recorded in the session ledger like every other call.

A harness session that set a contract cannot `complete()` while the contract is open: it is closed or the session is
aborted. `formamech://session/status` shows the open contract.

## 4. From words

`cad.propose_brief_from_text` reads windows such as *"stiffness 180-220 N/mm"*, *"between 180 and 220 N/mm"*,
*"200 ± 20 N/mm"*, *"deflect at most 0.5 mm"*, *"must not move more than 0.5 mm"* or *"weigh under 150 g"*. A window
needs a quantity word, a bound and a unit, so *"carries 50 kg"* stays a load. The words it reads are blanked before
the load case is read, so the N/mm of a stiffness is not taken for a line load. The evidence follows the words
(*FE-verified*, *held-out*, *certified*); when the words say nothing, the stricter FEM_HELD_OUT is assumed and the
result says so. A safety factor in the words is also held as a window, and so is *"has to take 2 million load cycles"*:
it goes into the brief as `load_cycles` and into the contract as a window on `cycles_until_crack`. The result is `proposed_contract`, never
applied until `cad.set_requirement_contract_3d` is called.

## 5. Example

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir":"box","template":"box","mesh_size_mm":7,"element_type":"tet4"}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{"workspace_dir":"box",
  "faces":[{"face_tag":"face-0001","role":"clamped"},{"face_tag":"face-0002","role":"loaded","force_n":[0,0,-500]}],
  "material":{"preset":"steel-s355"},"safety_factor_target":2}'
formamech agent invoke cad.set_requirement_contract_3d --workspace ./study --args-json '{"workspace_dir":"box",
  "requirements":[{"qoi":"stiffness_n_per_mm","min":25000,"evidence":"CERTIFIED_BOUND"},
                  {"qoi":"max_displacement_mm","max":0.05,"evidence":"FEM_HELD_OUT"}]}'
formamech agent invoke certify.check_part_3d --workspace ./study --args-json '{"workspace_dir":"box"}'
formamech agent invoke certify.close_contract_3d --workspace ./study --args-json '{"workspace_dir":"box"}'
```

On this 7 mm TET4 box the displacement window is met in all three scenarios, but the certified stiffness window is
not proven, so the close is refused with `CONTRACT_NOT_SATISFIED`. The reason says why: either the certified interval
straddles 25,000 N/mm (the hint is then to remesh finer) or the certificate is an estimate rather than a bound (the
hint is then to ask for FEM evidence on that window).

## 6. Limits

- **Numerical evidence only.** A closed contract says that the discrete FEM model of the part, under the stated brief,
  meets the windows. It is not an experimental validation, not a regulatory certificate and not a buckling
  assessment.
- **A life is a rough number.** It rests on a median S-N curve of smooth bars unless you give your own, and on load
  cycles that are all the same. Ask for more cycles than the part will see, or for a higher safety factor.
- **A certified window needs a certificate that is a bound.** The contract uses the Tier 1.25 energy interval only
  when the certificate's admissibility audit passed and the interval contains the solve's own strain energy. When the
  recovered stress is not in equilibrium with the loads, the interval is an estimate, not a bound, and a finer mesh
  does not change that; the window is then reported unproven, with the measured traction mismatch, and the next step
  is to ask for FEM evidence on that window instead.
- **A window on the peak stress or the safety factor needs a peak that holds.** The part check follows it onto finer
  meshes ([a peak stress that holds](design-brief-and-part-check.md#a-peak-stress-that-holds)). What it may still gain
  there counts against the window. An inner corner without a radius is judged by the radius it needs for this window.
  The window is unproven when that is more than the real part is assumed to have, and also when the peak was not
  followed, as in reports of earlier versions.
- **Stiffness is a linear-elastic secant value** for a large-deformation solve, and undefined when the loads cancel
  (the window is then unproven).
- The evidence comes from the 3D part check, the load cycles and the breaking load. Windows on dynamic stiffness and loss factor for the elastomer
  bushing are the natural next quantity.
