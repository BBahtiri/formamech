# Check your own model against a solver

You have a surrogate from PhysicsNeMo, plain PyTorch or anywhere else. This example
shows how FormaMech judges it without ever running its code: FormaMech writes load
cases, your model writes its answers, and FormaMech solves the same cases and compares.

## Read the result of a finished check (seconds, no training, no solving)

`expected/` holds one complete input file per quantity, from a real run of this example.
Each lists every case with its split, the model's value, the solver's value and the unit,
and the ratios and force residuals the statistics run on.

```bash
python -m pip install -e ".[verify]"    # from a clone of the repository
formamech qualify external examples/check_your_model/expected/peak_von_mises.study_input.json
formamech qualify external examples/check_your_model/expected/max_displacement.study_input.json
```

| Input file | Verdict | Exit status | Interval held for | Sent back to the solver |
|---|---|---:|---:|---:|
| `peak_von_mises.study_input.json` | `NOT_QUALIFIED` | 3 | 21 of 30 held-out loads | 30 of 30 |
| `max_displacement.study_input.json` | `QUALIFIED` | 0 | 25 of 30 held-out loads | 0 of 30 |

So the small network here can be trusted for how far the bracket moves, and not for how
high the stress gets. At 5 % tolerance it was within reach on 30 of 30 loads for the
displacement (median gap 0.42 %) and on 10 of 30 for the peak stress (median gap 6.5 %).

## Run the whole check (about four minutes on a CPU)

```bash
python -m pip install -e ".[verify,cad-gpl]"    # adds gmsh (GPL) for meshing
python -m examples.check_your_model --output check-output
```

It meshes a rubber L-bracket, writes 70 load cases and 40 solved practice loads, trains
`my_model.py` in its own process, and checks the answers. The report is under
`check-output/bracket/model_test/checks/`. Your numbers can differ a little from the ones
above, because training and meshing depend on the platform.

## Use your own model

1. Write the test for your part (`validate.prepare_model_test_3d`, on the Workbench's
   Validate page, the command line or MCP).
2. Read `cases.npz` from the test folder: the mesh, the held nodes and the loads of each
   case, and no answers.
3. Save one `.npz` with `case_id` and `displacement_mm` (cases, nodes, 3),
   `von_mises_mpa` (cases, nodes), or both.
4. Check it (`validate.check_outside_model_3d`).

`my_model.py` shows both ends in under 120 lines. The file formats, what the verdict
means and its limits are in
[docs/check-your-own-model.md](../../docs/check-your-own-model.md).
