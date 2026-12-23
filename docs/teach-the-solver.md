# Teach the solver your part

If you solve one part again and again, under other loads, on a finer mesh, in the held-out loads of a
[part check](design-brief-and-part-check.md) or as one of twenty [design candidates](design-brief-and-part-check.md#3-compare-candidates-against-the-brief),
each solve starts from nothing. The solver loads the undeformed part and works its way to the answer in 10 to
30 iterations, though the last answer was almost the same.

`surrogate.teach_solver_3d` changes that. The solver practises on a coarse mesh of your part, and from then
on every static solve starts close to its answer. It needs about a third of the iterations and gives the same
result.

## Run it

In the Workbench, run the static stress analysis once and take **Teach the solver your part** from its next
steps, or open **Surrogate**. On the command line:

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 3}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "bracket",
  "material": {"name": "Silicone rubber", "youngs_modulus_mpa": 3, "poisson_ratio": 0.4,
               "density_g_per_cm3": 1.1, "allowable_von_mises_mpa": 1.5},
  "faces": [{"face_tag": "face-0004", "role": "clamped"},
            {"face_tag": "face-0006", "role": "loaded", "force_n": [0, -2.5, 0]}]}'
formamech agent invoke fem.solve_3d_solid --workspace ./study --args-json '{"workspace_dir": "bracket"}'
formamech agent invoke surrogate.teach_solver_3d --workspace ./study --dry-run \
  --args-json '{"workspace_dir": "bracket"}'
formamech agent invoke surrogate.teach_solver_3d --workspace ./study --args-json '{"workspace_dir": "bracket"}'
```

> A static solve of this part now takes about 4 iterations instead of 20, and gives the same result. Teaching
> it took 57 s, which has paid off after 6 solves.

![A taught solver in the Workbench: one static solve of the bracket takes 4 iterations and 2 seconds instead of 20 iterations and 13 seconds](assets/workbench/workbench-taught-solver.png)

There is nothing to switch on. The stress analysis (`fem.solve_3d_solid`), the part check
(`certify.check_part_3d`) and the candidate ranking (`design.rank_candidates_3d`) use the lesson as soon as it
is there, and say in `start` where each solve began. `trained_start: "off"` leaves it out.

**Is it worth it?** The dry run says so before anything is spent: how many solves the lesson takes, how long
that is, and after how many solves of your part it has paid off. It takes the time from your last static
solve. For a part that you solve twice, leave it.

## What it practises

| Argument | Default | What it does |
|---|---|---|
| `load_from`, `load_to` | 0.2, 1.5 | Smallest and largest load, as multiples of the load in your brief |
| `turn_deg` | 15 | How far the loads turn |
| `shift` | 0.25 | How much two to four different loads change against each other |
| `proportions` | 0 | How much length, width and height change. Take 0.1 before you rank candidates or optimise the shape |
| `solves` | 16, or 5 for each thing that varies | More solves make the prediction closer |
| `held_out` | 4 | Loads it is tested on afterwards, each solved with and without the lesson |
| `training_nodes` | 1500 | Size of the coarse mesh. A finer part is meshed again from its CAD file |

A call that runs out of time stops with `TRAINING_STOPPED_AT_TIME_LIMIT` and keeps its solves. The same call
goes on from there, and no solve is charged twice.

## Why the result stays the same

The prediction is only the place where Newton's method starts. The equations, the mesh and the tolerance are
those of the solve without it, so the answer agrees to the tolerance, and its certificate and claim level are
those of any exact solve. `start` in the result and the ledger name the model that was used. What could go wrong is handled where it can:

- **A poor prediction.** The model knows how far off it is likely to be. If that is more than 10 %, and the
  prediction holds more energy than the undeformed part, the solve starts from the undeformed part.
- **A start that does not lead to a solution** is given up after 12 iterations at most, and the solve is
  repeated from the undeformed part. The iterations it cost are in `start`.
- **Another part.** Loads or supports on other faces, or a part of another shape, are recognised and solved
  without the lesson. The result says so and links to the next lesson.
- **A part with more than one equilibrium,** such as one that snaps through. If the lesson finds that a trained
  start leads to another shape than the undeformed part does, it is not kept. See
  [buckling and snap-through](buckling-and-snap-through.md). A lesson tests a few loads only, so solve a slender
  part that could snap with `trained_start: "off"` once before you rely on it.

## How well it does

Each row is a lesson as the defaults give it, then tried on loads that it had not seen. `scripts/verify_trained_start.py`
repeats all of them.

| Bracket | Unseen loads | Iterations, median | Fewest saved | Largest difference of the results |
|---|---|---|---|---|
| Rubber, moves up to 26 mm, loads change | 30 | 18 to 5 | 1.9 times fewer | 3e-10 |
| The same, proportions change by 10 % as well | 30 | 18 to 6 | 2.0 times fewer | 7e-10 |
| Stiff plastic, moves up to 2 mm | 30 | 10 to 3 | 2.0 times fewer | 3e-12 |
| Rubber, taught on 1,576 nodes and used on 4,577 | 6 | 16.5 to 5 | 2.2 times fewer | 2e-10 |

No solve lost its solution, and none fell back to the undeformed part. The numbers are in
`docs/assets/validation/trained_start_check.json`.

## What it is

The displacements of the practice solves are written in their main shapes, of which a dozen or fewer carry
everything, and a Gaussian process finds how much of each belongs to a load. With a few dozen
examples to learn from this needs no graphics card, it is fitted in seconds, and it knows how sure it is.
Loads count relative to the stiffness of the material, so a softer rubber is the same as a larger load.

## Limits

- It helps static solves only. Analyses that follow a load step by step (past yield, rubber cycles, breaking
  load) start each step from the one before, and that is close already. Measured on a metal bracket past
  yield, a trained start saved 2 of 36 iterations over the whole history, so it is not offered there.
- The prediction is not shown or used as a result here. To answer loads from it, with an error band measured on
  your part, see [Try other loads without a solve](quick-answers.md).
- One lesson for one part and one way of holding and loading it. A new lesson replaces the last one.
