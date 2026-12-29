# Check your own model against the solver

You have a surrogate from PhysicsNeMo, plain PyTorch or anywhere else, and a part in a FormaMech project. This
check tells you how close the model comes to the solver on loads it has not seen, which of them it can answer and
which have to be solved. FormaMech never loads or runs your model. It writes load cases, reads your answers and
solves the same cases itself.

The part needs a mesh, supports and loads, as for any analysis (see [design brief and part check](design-brief-and-part-check.md)).

## The two steps

**1. Write the load cases** (`validate.prepare_model_test_3d`). The loads are drawn around the ones of your part's
setup: by default between 0.2 and 1.5 times their size, turned by up to 15 degrees. The test folder
(`model_test` in the part's folder) gets:

| File | What is in it |
|---|---|
| `test.json` | the part, material, load range, number of cases and a SHA-256 of the whole test |
| `cases.npz` | `case_id`, `nodes_mm`, `cells`, `held`, `face_traction_mpa`, `nodal_force_n`, `held_displacement_mm` and one `face_nodes__<tag>` per loaded face. No answers |
| `practice.npz` | only if you ask for `practice_cases`: more loads with their solved `displacement_mm` and `von_mises_mpa`, to check node order and units, or to train on. Each costs one solve. They are not part of the test |

**2. Check your answers** (`validate.check_outside_model_3d`). Save one `.npz` with:

- `case_id`, each case once, in any order;
- `displacement_mm` of shape (cases, nodes, 3), `von_mises_mpa` of shape (cases, nodes), or both.

Nodes are in the order of `nodes_mm`. A file with missing cases, wrong shapes or values that are not finite is
refused before anything is solved. So is a test that this project did not write, or that was edited since.

### In the Workbench

Open **Validate**, then **A surrogate from elsewhere**. Write the load cases, download `cases.npz`, run your model,
upload its file and check it. The result shows the verdict, the table, the worst case on the part in 3D and the
report files. The last check can be reopened without another solve.

### On the command line

```bash
formamech agent invoke validate.prepare_model_test_3d --workspace ./study \
  --args-json '{"workspace_dir":"bracket","practice_cases":40}'
# run your model on study/bracket/model_test/cases.npz, save study/predictions.npz
formamech agent invoke validate.check_outside_model_3d --workspace ./study --extend-budget --max-fem-solves 200 \
  --args-json '{"workspace_dir":"bracket","predictions_path":"predictions.npz","model_name":"my-model"}'
```

Agents use the same two capabilities over [MCP](agents.md).

A check solves every test load once, 70 with the default sizes, and keeps the solves. The next version of your
model is checked against the same ones without solving anything. A call that would pass its time limit stops with
`TRAINING_STOPPED_AT_TIME_LIMIT`; call it again and it goes on where it stopped.

## What is judged

Two quantities, each only if your file can say it: the **peak von Mises stress** and the **largest displacement**.
The gap of a load is |solver − model| / model.

The test has three sets of loads:

- **calibration** sets an interval around your model's value (split conformal);
- **validation** decides how much the force balance of each answer widens that interval. Without displacements there
  is no force balance and the interval is the same for every load;
- **holdout** is what the verdict is about.

A load is **answered by the model** when its interval is within your tolerance (5 % by default), and **goes to the
solver** otherwise. So does an answer that is far more out of force balance than any in calibration (more than twice
the worst one, and more than 1 % of the load). A quantity passes when all of these hold:

- the intervals cover the solver's value on the held-out loads as often as you asked (90 % by default), with the
  allowance that a finite number of loads needs;
- at most `max_solver_share` of the held-out loads go to the solver (10 % by default, 90 % at most);
- of the loads the model answers, no more are off by more than your tolerance than the share the interval may miss
  (10 % at 90 % coverage);
- with displacements: no answer turns elements inside out.

Some loads cannot be compared as they are, and count against the model:

- **A held node is moved** by more than the tolerance times the largest displacement. Smaller errors at the supports
  are set right before the comparison.
- **Elements are turned inside out.**
- **The solver finds no solution.** Nothing shows that the model can answer such a load, so it is not left out.

The model is `QUALIFIED` when every quantity it answered passes. The report also says for each held-out load whether
the model answers it, and gives the gap of the whole stress and displacement fields and the force each answer leaves
out of balance.

## The report

In `model_test/checks/<name>-<hash of the report>/`, so a check at another tolerance does not replace this one:

- `report.json` and `report.md`: verdict, findings, every case, the limits of the claim and a SHA-256;
- `references.npz`: what the solver found;
- one folder per quantity with `study_input.json` and its qualification dossier. Anyone can repeat the verdict from
  that one file, without your model or a solver: `formamech qualify external study_input.json --output repeated`
  (see [external surrogate qualification](epistemic-assurance.md#3-model-agnostic-external-surrogate-qualification)).

## What a verdict does not say

- The reference is the solver on the same mesh. It says nothing about the mesh, the material model or a test in the
  lab.
- The coverage is for new loads drawn like those of the test. It is a statistical statement, not a bound on the
  worst case.
- It is about one part with its supports and loaded faces. Another part, mesh, material or kind of load needs its
  own check.
- The test is blind only while the model has not learnt from its loads or solutions. The report counts earlier
  checks of these loads; after tuning a model on them, write a new test with another `seed`.

## Try it

[`examples/check_your_model`](https://github.com/BBahtiri/formamech/tree/main/examples/check_your_model) has a small
PyTorch model for a rubber bracket, the whole run as one command, and the input files of a finished check that you
can re-run without training or solving. In that run the model passed for the displacement and not for the peak
stress.
