# Which of your designs breaks first?

You have fifty brackets from a topology optimisation, and one question for each: does it carry the load, and
where does it break? The [breaking load](breaking-load.md) of one brittle part takes the solver minutes. For
fifty of them you wait for hours, and most of that time goes into designs that you throw away.

A **judge of designs** looks at their shapes instead. It is a neural operator that has learned how the stress
runs through parts of this kind. For each design it names the load at which it breaks, with an error band, and
the three places where the crack is most likely to start, in about a second. You pick the designs worth a solve,
and the solver confirms them, starting at the places the judge named.

It is for designs that share the holes they are held and loaded at, in a brittle material such as grey cast
iron. What is between the holes may look any way it likes.

## Rank your designs

In the Workbench, open **Surrogate**, go to **Rank your designs by the load that breaks them**, add the STL
files and run it. On the command line:

```bash
formamech agent invoke surrogate.judge_designs_3d --workspace ./study --args-json '{
  "workspace_dir": "brackets", "designs": ["designs"], "judge_dir": "judges/brackets",
  "needed_load_n": 30000}'
```

`designs` takes files and folders. `judge_dir` is the folder of a judge, which is copied into the project, so
that you name it once.

> 45 of 46 designs judged in 45 s. 45 kN are carried by 17, break 7, and are too close to tell for 21. The other
> one was not judged, and the list says why. 12_525 comes out best.

Each design gets its breaking load with the band around it, its volume and the places. **Carries the load** is
*yes* only when the whole band is above the load you need, *no* when the whole band is below it, and *open* in
between. With `rank_by: "load_per_volume"` the design that makes the most of its material comes first.

**Look closer** opens a design in 3D: the stress that opens a crack at the load that breaks it, and the three
places, numbered. So you see at once whether a design breaks in an arm that you can make thicker, or at a notch
that only needs a larger radius.

## Confirm the ones you choose

The ranking is an estimate. Under the 3D view of a design, take **Make it a part**, then **Break it with the
solver**. On the command line:

```bash
formamech agent invoke design.adopt_judged_design_3d --workspace ./study \
  --args-json '{"design": "bracket-17"}'
formamech agent invoke multiphysics.solve_phase_field_fracture_3d --workspace ./study \
  --args-json '{"workspace_dir": "study_3d_bracket-17", ...}'
```

The first call meshes the design in a folder of its own and writes its [brief](design-brief-and-part-check.md):
what it is held at, the load and the material. `break_with` in its answer holds the arguments of the second one.
From there it is a part like any other: check it, export it, mount it on a robot.

The solver starts with a fine mesh at the three places the judge named, and finds the load and the place itself.
That makes the answer safer rather than faster. By itself the solver refines the place that is stretched the
most, and sees a weaker one elsewhere late. Ten DeepJEB brackets were solved both ways: started by the judge,
five of them broke at another place, at a load 3 % to 5 % lower, and no load came out more than 1 % higher. One of
the five was repeated on a finer mesh, and there the solver's own search ended at the judge's place too.

When the part is stretched more somewhere else, the solver goes back to its own search and says so. The result
tells what the judge had expected, how far off the place was and whether the breaking load lies in the band.
`judged_start: "off"` leaves the judge out. If you know the place yourself, from a test or an
earlier solve, give it as [`starts_near_mm`](breaking-load.md#when-you-know-where-it-breaks).

## Teach a judge for your part

A judge knows one family: the holes, the direction of the load and the material. For yours, set the
[brief](design-brief-and-part-check.md) of one of the parts and name the designs to learn from:

```bash
formamech agent invoke surrogate.teach_design_judge_3d --workspace ./study --dry-run \
  --args-json '{"workspace_dir": "bracket", "designs": ["variants"]}'
```

In the Workbench it is **Teach a judge for your part**, in the same section. It does three things:

1. **Solve each design once, elastically.** That is the lesson: how the stress runs through it.
2. **Teach the operator** the stress of these designs, and above all where and how high its peak is.
3. **Break some designs with the phase-field solver** that the operator has not learned from. They set the error
   band. Then they are compared with what the judge says, and the result lists each one.

| Argument | Default | What it does |
|---|---|---|
| `designs` | | STL files or folders of them. 42 at least, a few hundred make a good judge |
| `broken` | 22 | Designs that the solver breaks for the band. 22 give a band for 90 % of designs, 11 one for 80 % |
| `intact_within_mm` | the smallest hole radius | Width around the holes in which no crack starts, as under the head of a bolt |
| `mesh_size_mm` | twice the ball over which stress is averaged | Mesh of the elastic solves |
| `max_nodes` | 60,000 | Largest mesh of a solve that breaks a design |
| `passes` | 30 to 200, fewer with more designs | How often the operator goes through the lessons |

A dry run says how many solves are to be done. Teaching takes hours for hundreds of designs. A call that runs out
of time stops with `TRAINING_STOPPED_AT_TIME_LIMIT` and keeps what it has: the same call goes on from there, also
after you have added designs. All of it runs on the processor.

## Why the stress, and not the breaking load itself

An operator that learns breaking loads directly needs thousands of parts that were broken, at minutes each. The
elastic stress of a part takes seconds, and there is more in it to learn from: a value at every place, not one
number per part.

The step from the stress to the breaking load is an old one. A brittle part does not break where the stress is
highest at a point, which at a sharp corner grows without end the finer the mesh is. It breaks where the stress
is too high *over a distance*, and that distance belongs to the material: it follows from its stiffness,
toughness and strength, `E G / f²` (the theory of critical distances, Taylor 2007). The judge averages the stress over a ball of that size. The
average at which parts of the family break is measured on those that the solver broke.

This also says what a judge can be used for: any material with nearly the same distance, whatever its strength.
Another material needs another judge, and gets a refusal until then.

## How well it does

[Study 5](open-source-3d-studies.md#study-5-which-jet-engine-bracket-breaks-first-deepjeb) taught a judge on
DeepJEB, a public set of jet engine brackets with their elastic stress: 1,843 brackets to learn from, and
58 others that the solver broke for the error band. Then it was asked about 45 brackets that were set aside
before the training, and the solver broke the same 45 in grey cast iron.

| What says it | Error of the breaking load, median | 90 % of brackets within | Breaks within 10 mm of the first place | ... of one of its places |
|---|---:|---:|---:|---:|
| **The judge** (operator, no solve) | 3.8 % | 10 % | 32 of 45 | 41 of 45 |
| One elastic solve of the bracket itself, on a mesh of its own | 3.6 % | 9.7 % | 31 of 45 | 43 of 45 |
| Regression on 40 shape modes, from the same lessons | 7.2 % | 27 % | 7 of 45 |  |
| The most similar bracket among the lessons | 14 % | 40 % | 13 of 45 |  |
| The same answer for every bracket | 23 % | 46 % | 9 of 45 |  |

- **The band held:** 44 of 45 breaking loads lay in it, and it promises 90 %. It was −20 % to +24 % wide.
- **It took 0.9 s for each bracket** on four processor cores, from the STL file to the answer.
- **An elastic solve of the bracket itself is the more accurate look** when you have the time to mesh and solve each
  one. The judge comes near to it without a mesh.

## What it refuses

- **A design with other holes,** or one that reaches out of the space of the family. The answer names the hole
  that is missing.
- **A shape unlike those it has learned.** The operator's own picture of a shape is compared with those of the
  lessons.
- **A skin with gaps,** which does not say what is inside.
- **Another material,** when its crack forms over another distance.

Such a design is listed with the reason and without a load.

## When to look twice

- **The best of many.** When you pick the highest of a hundred estimates, you also pick a lucky error. Expect the
  winner to come out a little lower, and confirm it with the solver.
- **The band is measured against the solver, not against a test.** What the solver leaves out, such as casting
  flaws and residual stress, the judge leaves out as well. See
  [when to look twice](breaking-load.md#when-to-look-twice) for the breaking load.
- **One load.** The judge knows the first break under the load it has learned. A part that sees several loads
  needs a judge for each.
