# Design brief and certified part check

Most engineering questions are not "solve this sample block". They are *"will my part carry this load?"*. A design
brief states that question once, on your own 3D part, and the certified part check answers it with a verdict you
can audit.

The brief and the check are available everywhere the rest of FormaMech is: the Workbench (Geometry and Certify
pages), the command line (`formamech agent invoke`), the Python harness and any MCP client (through
`invoke_capability`). They are the same three capabilities underneath. A fourth and fifth, `design.rank_candidates_3d`
and `design.adopt_candidate_3d`, check several candidate parts against the same brief and rank them (section 3).
What the part must achieve (stiffness, displacement, stress, safety factor, mass windows) is stated in a
[requirement contract](requirement-contracts.md), which closes only on the receipts of this check.

## 1. State the problem once: the design brief

| Capability | Cost | What it does |
| --- | --- | --- |
| `cad.list_faces_3d` | no solve | Lists the faces of the imported part: kind (plane, cylinder, ...), area, outward normal, which side of the bounding box it lies on, and its current role. |
| `cad.set_design_brief_3d` | no solve | Writes `design_brief_3d.json` beside the workspace and sets the face assignments from it. |
| `certify.check_part_3d` | 3 exact solves, 2 to 6 on finer meshes (more with sensitivities) | Checks the part against the brief. |

A brief names:

- **Clamped faces.** Held fixed in all three directions.
- **Loaded faces.** Either a total *force* in N, spread evenly over the face, or a *pressure* in MPa pushing into
  the face. A load on a face is the force divided by that face's area, so the number you type is the number the part
  carries. A design step never lightens a load: where rounding, a lighter or reshaped version, or another candidate
  leaves a face with a pressure smaller, that version gets a higher pressure with the same total force, and the result
  states both. A file that you changed yourself and import again keeps its pressure, and the call says what that does
  to the force.
- **Material.** A preset (aluminium 6061-T6 and 7075-T6, titanium Ti-6Al-4V, steel S355, stainless 316L,
  grey cast iron GJL-250, concrete C30/37) or your own Young's modulus, Poisson's ratio and density. The preset
  numbers are typical handbook values, not a material certificate.
- **Allowable von Mises stress.** Your decision. A preset suggests the yield strength; derate it as your standard
  requires. Cast iron and concrete crack before they yield, so theirs is the tensile strength, and
  [the load at which the part breaks](breaking-load.md) says more about them.
- **Safety factor to reach** (default 1.5, between 1 and 20).
- **How often the load comes** (`load_cycles`, only when it comes again and again): the load cycles that the part has
  to take, and whether the load goes away in between or turns around. See [a load that comes again and
  again](#a-load-that-comes-again-and-again).

Every face you do not name is free. Faces are referred to by tag (`face-0004`), and a brief that names a face the
part does not have is refused rather than guessed.

**A changed version of the part keeps its brief.** Change the part in your CAD tool and import it again into the same
workspace (`cad.import_3d`, or *Import* on the Geometry page). The numbers of the faces are usually different then, so
every face of the brief is looked up by its place. When each one is still where it was, also if it is a bit
larger or smaller or was cut in two, the supports, loads and material are kept. When one of them moved, the brief is not
applied, and the answer names the face.

Saving a brief also sets the supports and loads of the workspace. `fem.solve_3d_solid` then solves the same
problem, and when the call names no material of its own, with the brief's material (the ledger records that as a
resolved argument). A material identified from data (`active_material.json`) or named in the call wins over the
brief.

!!! note "One statement of the problem"
    If another surface changes the face assignments after the brief was saved (for example the classic
    interface), the brief and the analysis no longer agree. The check then refuses and the Workbench shows the
    brief as out of date, so a verdict is never stated for a different problem than the one solved.

### In the Workbench

On the **Geometry** page the part is shown with every face coloured by its role (blue clamped, teal supported,
orange loaded, grey free). Click a face, or use the table, and choose *Clamp it*, *Support it* or *Load it*. A
supported face is a pin or a roller: it holds only the directions you tick (it starts with the direction the face
looks along) and lets the part slide along the others. A beam on a pin and a roller is a clamp at one end and a
support at the other, not two clamps; two clamps make it far stiffer than it is. Yellow arrows show the direction of each
load, so a wrong sign shows up in the picture before it shows up in a result. For a round face, *Force from a pin or
bolt in the hole* states [a load through a pin](#a-pin-or-bolt-in-a-hole). **Save brief** writes it. The
**Analysis** page says which supports and loads the next solve uses.

### On the command line

```text
formamech agent invoke cad.generate_sample_3d --workspace ./study --args-json '{"workspace_dir":"box","template":"box"}'
formamech agent invoke cad.list_faces_3d       --workspace ./study --args-json '{"workspace_dir":"box"}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "box",
  "faces": [
    {"face_tag": "face-0001", "role": "clamped"},
    {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]}
  ],
  "material": {"preset": "steel-s355"},
  "safety_factor_target": 1.5
}'
# a pin or roller: {"face_tag": "face-0003", "role": "supported", "fixed": ["y", "z"]}
# a force through a pin in a hole: {"face_tag": "face-0004", "role": "loaded", "force_n": [900, 0, 0], "pin": true}
formamech agent invoke certify.check_part_3d   --workspace ./study --args-json '{"workspace_dir":"box"}'
```

## 2. The check

`certify.check_part_3d` runs, in order:

1. **Tier 0, before any solve.** Mesh health (no slivers or inverted elements), a locking check for linear
   tetrahedra at a high Poisson's ratio. A part that fails is **refused** with the reason and no solve is spent.
2. **An exact nonlinear FEM solve** under the briefed loads. Tier 0 continues on the result: the solver converged,
   no element inverted, the clamped faces did not move.
3. **Tier 1.25**: the Prager-Synge hypercircle certificate on the strain energy of that solution (see
   [Deterministic certification](deterministic-certification.md)). The interval starts at the energy of the field
   the solver returned, read with the element's own shape functions (quadratic on TET10). Its upper side is a bound
   only if the stress behind it is in equilibrium with the loads, and the check measures that
   (`tier1_25.static_admissibility`). The averaged stress the check recovers from the solution is not in
   equilibrium (its traction on free faces is typically off by tens of percent of the peak stress, on any mesh), so
   today the interval is reported as an **estimate**, the certificate does not pass, and the claim is
   `DISCRETE_FEM_VERIFIED`. A finer mesh narrows the estimate but does not make it a bound.
4. **The peak stress on finer meshes**, until it holds. One mesh does not tell how high the stress really gets. The
   check meshes your CAD file again with smaller elements around the most stressed places, solves again, and stops
   when the peak changes by less than 3% for elements half as long ([below](#a-peak-stress-that-holds)).
5. **Two held-out solves** on the finest of these meshes: the load scaled up (default +10%) and every load vector
   turned (default 10 degrees about one fixed axis). They test whether the answer survives a load that is a little
   off, which is the usual way a part that passes on paper fails in service.
6. **The hotspot**: the face where the stress peaks.
7. **Face sensitivities**, only when the part does not pass (or when asked for): for the free faces nearest the
   hotspot, how much moving each face along its normal changes the peak stress and the mass, ranked, with a plain
   edit ("offset face-0005 outward"). Each face costs one more exact solve and is skipped, not faked, when the
   solve budget is out.

### A peak stress that holds

Around a hole or in a radius a coarse mesh shows the peak **too low**. A plate with a hole, 40 x 60 x 4 mm with a
radius of 5 mm, gives on a 5 mm mesh 31.3 MPa under a pull of 10 MPa. On the finer meshes of the check it settles at
34.1 MPa, and Peterson's handbook has 34.6 MPa. The safety factor is taken from the finest mesh. The report lists the
peak on every mesh, and by how much it may still rise. When that much would take the safety factor below the target,
the verdict is `NEAR_MISS` instead of `PASS`.

Only the surroundings of the peak get smaller elements, so the finer meshes stay small: 3,600 nodes for the plate
above, where the whole part with such elements would need millions. A part without a CAD file is refined by cutting
its elements in two.

When not even one finer mesh can be solved, because it has more nodes than the session allows or the solves are used
up, the part does not pass. The verdict is `UNPROVEN` and says what was in the way. Give the part a coarser mesh to
start from, or start the session with a higher `--max-dofs`, and check again.

There are two places where the stress of a model never settles, because it has no highest value:

- **The edge of a clamp or a load.** An ideal clamp ends at once, a real one does not. Stress closer to such an edge
  than about half the thickness of the wall is left out, and the report says so. Look at that edge yourself when the
  part may break there.
- **An inner corner that is drawn without a radius.** Here the stress rises by 37% (at right angles) each time the
  elements are halved. A real corner has a radius, and that decides whether the part cracks there. The check
  therefore says **which radius each sharp inner corner needs** to carry your load.

A corner that needs more than 0.05 mm makes the verdict `UNPROVEN`. That is what ISO 13715 allows for an edge that a
drawing calls sharp, so any real corner has about that much. You then have two ways on:

- Give the corner a radius and check again. This is the exact answer. `design.round_corners_3d` (*Round it in the CAD
  file* below the result on the Certify page) does it for you: it writes the radius into a copy of your STEP file,
  meshes it and keeps your supports and loads. Without a radius of your own it takes what the corner needs, rounded up to
  the next radius of DIN 250. You can also draw the radius in your CAD tool and import the file again.
- If the real part has a radius there that the file leaves out, state the smallest one it has (`corner_radius_mm`, on
  the Certify page under *More options*).

The radius is an estimate from the stress in the sharp corner and the angle of the material (Williams, 1952). For
brackets with inner corners of 210 to 300 degrees and radii of 0.25 to 2 mm it was 1.2 to 1.8 times the radius that
really gave that stress, so it errs on the safe side. The stress in those radii still rose by up to 7% on the last mesh.
`scripts/verify_corner_radius.py` repeats the comparison ([numbers](assets/validation/corner_radius_check.json)). A
bracket that needs 0.55 mm according to the check has a safety factor of 1.60 with a radius of 0.55 mm, for a target
of 1.5.

`peak_check: "never"` keeps to the mesh of the part, as the check did before. A PASS then says that it holds for this
mesh only.

### A load that comes again and again

A part that carries its load once can crack after a million times of it. When the brief says how often the load comes,
the check compares the peak stress with the **lower of two stresses**: the allowable one, and the one that the S-N curve
of the material gives for that many cycles, with Goodman's correction for the mean stress.

```json
"load_cycles": {"planned_cycles": 2000000, "load_ratio": 0}
```

`load_ratio` is the lowest load of a cycle over the highest: 0 when the load goes away and comes back, -1 when it turns
around. For steel S355 and two million cycles of a load that comes and goes, the limit is 268 MPa instead of 355 MPa.
Everything that rests on the limit follows: the safety factor, the verdict, the ranking of candidates, the radius that a
sharp corner needs, and *Lighten a part* and *Reshape a part*. The report also says after how many cycles a crack starts,
for your load and for each changed one (`cycles_until_crack`).

The metals of the brief bring a typical S-N curve. For another material give its tensile strength and `alloy_family`, or
the curve of its datasheet (`ultimate_tensile_mpa`, `fatigue_strength_coeff_mpa`, `fatigue_strength_exp` and
`endurance_limit_mpa`). Without them the brief is refused, because a guessed curve would decide the verdict.

A curve from the tensile strength is an estimate, and the typical curves of the metals of the brief are such
estimates too. Every result that counts load cycles with one warns of it: eight in ten smooth test bars last
within a factor of about 3 (steel) or 4 (aluminium) of the life it gives, and a notched part can be much
further off. Give the curve of your material's tests before you decide on a part.

This is the time until a crack starts. How long the part lasts from there until it breaks is a solve of its own,
[How many load cycles does your part take?](load-cycles.md), which takes the cycles, the load ratio and the curve from
the brief. A brief without `load_cycles` is checked as before.

### A pin or bolt in a hole

A pin does not pull a hole evenly: it presses on the side it is pushed against and lets go of the other. Add
`"pin": true` to a loaded face with a `force_n`, and the solve spreads the force that way, most where the wall faces the
force squarely. Mark every face of the hole, each with its share of the force. A force that no pin in those faces could
give is refused. Spread evenly over the pressed half instead, the same force gave a test lug a peak stress 1.6 times as
high. The pin itself is not in the model, so friction, clearance, the pin's bending and a press fit are left out.
Where the check turns the load to see what a wrong direction would do, it turns a pin load around its hole, and so
does a [learned part](teach-the-solver.md).

When the load comes again and again, the life of the hole is **not** read off the S-N curve: on test lugs it gave 42
times the life. A pin frets its hole and a crack starts early, so the check counts how a crack grows from 0.127 mm at
the most pulled place of the hole (the flaw that aircraft practice assumes there, JSSG-2006, with the growth law of
BS 7910). `cycles_until_crack` is then the lower of the two answers, and `pin_hole` in the report says where the crack
is and how much load the planned cycles allow. It needs a steel, aluminium or titanium.

**Read it as a lower bound, not as the life to expect.** Nothing in it is fitted to tests, and on lugs of aluminium
7075-T651 it came out 8 to 14 times short:

| Lug, largest load | Tests, median | Counted |
| --- | --- | --- |
| 9.5 kN | 113,500 cycles | 13,500 |
| 12 kN | 73,900 | 6,700 |
| 20 kN | 18,300 | 1,400 |
| 24 kN | 11,400 | 840 |
| 28 kN | 6,200 | 530 |

Some tools do not take a pin load yet and say so: the sensor tools, the judge of which design breaks first, and
`multiphysics.solve_fatigue_life_3d` without a crack to start from (`with_crack`, with the place and direction from
`pin_hole`).

### The verdict

| Verdict | Meaning |
| --- | --- |
| **PASS** | The safety factor under your load meets the target **and** both held-out solves keep at least 95% of it. |
| **NEAR_MISS** | The nominal safety factor is within 15% below the target, **or** it meets the target but a held-out load, or what the peak stress may still gain on finer meshes, does not keep the margin. |
| **UNPROVEN** | The part meets the target, but the model cannot tell for all of it: a sharp inner corner needs a larger radius than is assumed, the peak stress was still changing when the time or the solves ran out, or it could not be followed onto a finer mesh at all. |
| **FAIL** | The nominal safety factor is more than 15% below the target. |
| **REFUSED** | A Tier 0 check failed, so no safety factor is claimed. |

The safety factor is the allowable stress, or the lower stress of a load that comes again and again, divided by the *larger* of the nodal peak and the Gauss-point peak von
Mises stress, so it errs on the safe side of the two, and it is that of the part away from the places above. With
`held_out` switched off the check solves once and says
that the margin to a changed load was not checked.

The held-out numbers are fixed in the request (`overload_factor`, `direction_shift_deg`, `held_out_margin`) and
recorded in the report. The direction shift is one deterministic axis, perpendicular to the resultant load, not a
sweep of directions.

### How credible the result is

A safety factor is one number. Whoever has to rely on it asks what it rests on: is the mesh fine enough, did anybody
check the inputs, was a real part ever tested? ASME V&V 40-2018 has 13 such questions, the credibility factors. Every
part check puts what your project knows under each of them, for each statement that rests on it: the part check itself,
your [quick answers for other loads](quick-answers.md) if there are any, and the
[life the part has used on a robot](bring-your-own-robot.md#what-the-part-has-been-through) if you count its logs.

![The credibility table of a part check: the reading, the statements, and the evidence with the next step for each factor](assets/workbench/workbench-credibility-table.png)

| In the table | Meaning |
| --- | --- |
| **answered** (`SHOWN`) | The evidence answers the question for this statement. |
| **in part** (`PARTLY`) | There is evidence, and something is missing. |
| **speaks against it** (`AGAINST`) | For example a peak stress that was still changing, a sharp corner that needs a larger radius, error bands that no longer hold, or a review that turned the report down. |
| **no evidence yet** (`NONE`) | Nothing in the project says anything about it. The table names the step that would. |

Six of the 13 factors are about tests. Only readings of a real part count for them: a [calibration of the sensor
twin](identify-from-sensors-and-words.md) whose readings you give as measured, and never more than *in part*, because sensors do not
measure the peak stress. Readings that FormaMech simulated do not count, and neither does the agreement of two
computations.

Evidence often comes after the check: more solves against the error bands, a proof load with strain gages, a colleague who
signs the report off, another log of the robot. *Update with the latest evidence* on Certify, or `governance.credibility_table_3d`, takes it in
without a new solve. The report stays as it is, so a sign-off on it stays valid.

```bash
formamech agent invoke governance.credibility_table_3d --workspace ./study --args-json '{"workspace_dir": "box"}'
```

The table is part of the credibility passport and of its hash. It grades nothing and is no statement of conformity: how
much evidence is enough depends on what a wrong decision would do, and that is for you to set.

### What it writes

Under `<workspace>/certification_3d/`:

- `part_check.json`: the report, with the numbers of every solve, the checks that ran, the verdict and its reasons.
- `credibility_passport.json`: a passport for the result, laid out after ASME V&V 40, with its context of use and the
  credibility table. `governance.verify_credibility_passport` verifies it as it is.
- `credibility_passport.html`: the same as a page to hand over, which checks its own hash in the browser.

and under `<workspace>/results_3d/`: `part_check_fields.npz` (and `latest_fem_3d.npz`, so
`export.vtu_or_glb_3d` and the surrogate capabilities can use the certified solution without a second solve).

The report's `receipt_sha256` is the SHA-256 of its canonical JSON without the fields that change from run to run
(`receipt_excludes`: the time the certificate took, its own hash, and the passport hash, which carries a
timestamp). The same part under the same brief therefore gets the same receipt, unless the time for the call ran out before the
peak stress held, and
`piginot.certify.part_check.part_check_receipt(report)` recomputes it from a saved file to show it was not edited.
The call also lands in the hash-chained session ledger like any other capability.

## 3. Compare candidates against the brief

A brief answers "does *this* part carry the load?". The usual next question is "is there a lighter part that
does?". `design.rank_candidates_3d` takes the brief of the part in the workspace and checks several candidates
against it, then ranks them. On the Design page it is the card **Compare candidates against your brief**.

### What can be a candidate

- **The current part** (`include_current`, on by default). It is checked exactly as `certify.check_part_3d` checks
  it, and its row carries the same safety factor to the last digit.
- **Variants drawn from the three built-in parametric families** (holed block, L-bracket, mounting lug), a
  deterministic Halton design of experiments per family (`families`: `family`, `count`, `seed_offset`). The STEP
  file of every variant is kept under `<workspace>/candidates_3d/steps/`.
- **STEP files of the project** (`step_paths`), meshed at the same `mesh_size_mm` as the variants.

At most `max_candidates` (default 16, never more than 24) are accepted per call. Asking for more is refused rather
than cut, so the table never silently shows less than you asked for.

### How the brief is carried to another part

Face names mean nothing on another solid (`face-0004` is a different face of every STEP file).

**A STEP file with a changed version of your part** is matched **by place**: when every briefed face, also one in a bore
or on a slope, is still where it was, the candidate is held and loaded there (`matched_by: "place"`).

For any other part the brief is turned into **selectors**: the side of the bounding box each briefed face lies on
(`x_min` ... `z_max`). A candidate is then matched by those sides:

- A **force** keeps its total. It is spread over every matched face, so a wider loaded face carries the same load
  at a lower stress. A **pressure** pushes into each matched face along its outward normal. Where the side is smaller
  than on your part, the pressure is raised so that the total force stays.
- A candidate with **no face on a needed side** is reported `UNMATCHED` and is **not solved**. The same goes for a
  candidate that would need one face to be both clamped and loaded. A face is never guessed.
- A brief that cannot be written as selectors (a face on a cylinder or a slanted face, or a side of which the brief
  covers only some faces) cannot get to a part of another shape. Such a STEP file is reported `UNMATCHED` with the face
  named, and a call that asks for variants of the built-in families is refused before any solve.

### What each row is

Every matched candidate is solved like a single part, with the material, the allowable stress and the safety-factor
target **of the brief** (1 exact solve, or 3 with the held-out loads; the face sensitivities are not run), first on the
mesh it came with. The part that leads then gets the full check: its peak stress is followed onto finer meshes and its
energy gets the Tier 1.25 certificate. When that costs it the lead, so does the next one, for up to three parts. So the
part on top has a safety factor that holds, and `peak_status` says for each row whether it was followed. When the peak
of the leader cannot be followed, it keeps its place, and a warning says why. With
`peak_check: "never"` nothing is followed, and every row has the certificate of its own mesh. A row reports the verdict,
the safety factor, the lowest held-out safety factor, the peak stress, the mass, the **safety factor per cm3**, the number of faces, the **share of analytic faces** (planes, cylinders and
cones, as against B-splines and other freeform faces), whether the stress peaks on a clamped or loaded face, and the
receipt of its own check. When the brief says how often the load comes, it also reports the load cycles until a crack
starts.

Ranking: parts that **PASS** come first, then **NEAR_MISS**, **UNPROVEN** and **FAIL**, then the ones that were refused,
unmatched or not run, which carry no rank. Within PASS the order is the criterion you pick (`rank_by`): the
`lightest` part (default), the highest `safety_factor`, or the highest safety factor per volume (`sf_per_volume`).
Ties go to the order the candidates were given in, so the same call gives the same table.

### What it costs, and what happens when it runs out

The call spends exact solves from the session budget and is bound by the per-call wall-time ceiling of the harness
(120 s by default). It does not fail when either runs out in the middle. The candidates it reached are ranked, the
rest are listed as `SKIPPED` with the reason (`FEM solve budget exhausted`, or `not started: the per-call time limit
would be reached`), and the summary says `time_limited`. A budget that cannot pay for even the first candidate
refuses the call. Run the remaining candidates in a second call.

The summary also states the **yield of the run**: how many candidates passed and how many exact solves it took
(`certified_parts`, `solves_per_certified_part`). Checking every candidate exactly is the baseline; a cheaper
screening step (a surrogate, a router) is worth its cost only if it finds the passing parts in fewer exact solves
than this number.

### What it writes, and taking a candidate over

Under `<workspace>/candidates_3d/`: `ranking.json` (schema `formamech.candidate-ranking-3d-v1`), `ranking.csv`
(one line per candidate in rank order, numbers at full precision) and `steps/`. The `receipt_sha256` of the ranking
is the SHA-256 of its canonical JSON, which holds no wall time, so the same call on the same part gives the same
receipt; `piginot.certify.candidate_ranking.ranking_receipt(doc)` recomputes it from the file.

`design.adopt_candidate_3d` imports one ranked candidate into a workspace of its own (`study_3d_<id>` by default)
and applies the brief of the ranking to it, matched in the same way. It refuses a ranking file whose receipt no longer
matches, a candidate that was not checked and the current part. The new workspace reads like any other: Analysis,
Certify and export work on it. `certify.check_part_3d` there gives the ranked safety factor again when the peak of
that part was followed in the ranking (`peak_status`). For the others it follows the peak now, so the number is often
lower than the ranked one. On the Design page this is the button **Use this part**.

```bash
formamech agent invoke design.rank_candidates_3d --workspace ./study --args-json '{
  "workspace_dir": "box",
  "families": [{"family": "parametric-holed-block", "count": 2}],
  "mesh_size_mm": 6.0, "rank_by": "lightest"
}'
formamech agent invoke design.adopt_candidate_3d --workspace ./study --args-json '{
  "workspace_dir": "box", "candidate_id": "holed-block-3d-s1-v000"
}'
```

!!! warning "Compare like with like"
    Safety factors are only comparable at the **same mesh size**. The current part keeps the mesh it was imported
    with; the variants and STEP files use `mesh_size_mm`, and only the leaders were followed onto finer meshes. A peak
    on a clamped or loaded face grows as the mesh is refined, so when many candidates peak there their order is soft:
    the ranking says so in its warnings. Without
    the held-out loads a PASS only means the nominal load is carried with the margin.

## 4. Make your own part lighter

`design.lighten_part_3d` answers the question the other way round: not which of these parts is the lightest, but **how
light can mine get and still carry its loads?** It cuts pockets into your CAD file where your brief needs the least
material, and compares the versions as in section 3. On the Design page it is the card **Lighten a part**.

1. **Which walls can have pockets.** Rays along x, y and z find every flat wall of the part, from one flat face to the
   flat face behind it. A pocket may go through it, but not through a face of the brief or one of `keep_faces`, and a
   rim of `min_wall_mm` stays around the wall, around every hole in it and beside every step.
2. **Where the material carries the least.** The part is solved about 20 to 60 times on a coarse mesh while the walls
   get thinner where that costs the least stiffness (topology optimisation, SIMP). The density is one number for the
   whole depth of a wall, so all it can make are pockets that go straight through. It counts your load and the same load
   turned by 10°, so the part is not made for one direction only.
3. **What a cutter can make.** The empty regions become pockets with straight sides and round corners of
   `cutter_radius_mm`, with at least `min_wall_mm` between them. They are cut in the CAD kernel, so the STEP file has
   exact planes and cylinders and no faceted surface.
4. **Which version is good enough.** The part and each version (`reductions_pct`, by default 10, 20, 30 and 40 %
   lighter) go through the check and the ranking of section 3. The lightest one that passes is on top, and **Use this
   part** takes it over with your brief. Nothing says that a version passes except its own exact solves. How much
   further a version gives way than your part (`times_softer`) comes from those solves too, as the ratio of the two
   strain energies under your loads on the mesh the candidates share. A version that was not solved has none.

Without `min_wall_mm` 6 % of the second largest dimension of the part stays. Without `cutter_radius_mm` the corners get
the radius of DIN 250 that is not below that wall and not below a tenth of the depth of the pocket.

An example: a plate of aluminium 6061-T6, 120 × 60 × 8 mm, screwed down at one end and loaded with 2000 N in a bore at
the other, with a safety factor of 1.5 to reach. The whole call took 8 minutes on four processor cores.

| Version | Mass | Safety factor | Verdict |
| --- | --- | --- | --- |
| **29 % lighter**, 4 pockets | 105.8 g | 2.72, holds on finer meshes | `PASS` |
| 20 % lighter, 3 pockets | 119.6 g | 3.05 on its own mesh | `PASS` |
| 4 % lighter, 1 pocket | 142.8 g | 3.64 on its own mesh | `PASS` |
| The part as it was | 149.2 g | 3.75 on its own mesh | `PASS` |
| 39 % lighter, 4 pockets | 91.3 g | 1.44, holds on finer meshes | `NEAR_MISS` |

The version that is 39 % lighter passed on its own mesh. The finer meshes showed that it does not.

A part without a flat wall that has room for a pocket is refused, and the message names the rim and the cutter that did
not fit. So is one without a CAD file. When the walls cannot give as much as you ask for, the notes of the result say so,
and the version is named by what was really taken.

What the search leaves out is for you to judge: it goes by stiffness, not by stress, buckling or vibration of the thin
walls that are left. The stress is checked afterwards. For thin walls also run
[Buckling and snap-through](buckling-and-snap-through.md), and for a load that repeats
[How many load cycles does your part take?](load-cycles.md)

## 5. Reshape your own part

`design.reshape_part_3d` is for a part that does not reach its safety factor, or has far more of it than it needs. It
**moves the flat faces of your CAD file**: outwards where the part is too weak, inwards where it is stronger than it has
to be. On the Design page it is the card **Reshape a part**, and a part check that comes out too weak links to it.

1. **Which faces can move.** Flat faces whose neighbours all stand at right angles to them. When such a face moves, its
   neighbours get longer or shorter and nothing else changes, so every hole keeps its place and its diameter. Faces of
   the brief stay, and so do those in `keep_faces`: name what another part touches. Round and sloped faces stay as well,
   and so do flat faces that end in a round or a slope. The result lists each of them with the reason.
2. **How far.** A wall gets at most 45 % thinner or 90 % thicker where it is thinnest. `max_move_mm` sets a smaller limit,
   `keep_outside` keeps the outer dimensions, and `may_thin: false` lets faces go outwards only.
3. **What each move does.** The search tries about 20 versions of the CAD file, each meshed and solved on a coarse mesh
   under your load, the load turned up and the load turned. From them it learns by which power the stress goes down when
   a wall gets thicker, and puts material where it brings the most for its volume. When the part has a part check, the
   search starts from the safety factor of that check, so it only has to find what changes.
4. **Which version is good enough.** There is one STEP file for each of `aims`, by default for 1.05, 1.2 and 1.4 times the
   safety factor of the brief. They go through the check and the ranking of section 3 together with the part as it is.
   The lightest one that passes is on top, and **Use this part** takes it over with your brief.

The plate of section 4 again, now with 6000 N. Its part check comes out as a `NEAR_MISS`: it reaches 1.16 of the 1.5 that
are asked for when the load is turned up. The whole call took 3 minutes on four processor cores.

| Version | What moved | Mass | Safety factor | Verdict |
| --- | --- | --- | --- | --- |
| **24 % heavier** | 2.8 mm thicker, 3.6 mm narrower, 2.6 mm shorter | 184.5 g | 1.69, holds on finer meshes | `PASS` |
| 42 % heavier | 4.5 mm thicker, 3.6 mm narrower, 3.4 mm shorter | 212.0 g | 1.97 on its own mesh | `PASS` |
| 71 % heavier | 7.0 mm thicker, 3.6 mm narrower, 3.4 mm shorter | 254.4 g | 2.30 on its own mesh | `PASS` |
| The part as it was | | 149.2 g | 1.25 on its own mesh | `FAIL` |

With 2000 N the same call takes material away instead. The plate gets half as heavy, 74.6 g, and has a safety factor of
2.07 that holds on finer meshes. Its faces may not move further.

When the faces have too little room for a safety factor, the notes say how far the part gets. A face of the brief stays
where it is, but it gets larger or smaller with the walls around it. The search leaves out versions in which it would be
less than half or more than twice as large. A loaded face that gets smaller keeps its total force, also when you gave
the load as a pressure.

The search looks at the stress only. It does not know how the part is made or what stands next to it, so give the faces
that matter to another part as `keep_faces`. For thin walls also run [Buckling and snap-through](buckling-and-snap-through.md).

## 6. What the verdict does not say

!!! warning "Numerical verification, not experimental validation"
    A PASS means: *the discrete FEM model of this part, under this brief, meets the margin.* The claim reads
    `HYPERCIRCLE_CERTIFIED` only when the Tier 1.25 certificate passed, which needs a stress measured to be in
    equilibrium with the loads. The check builds such a stress on straight-sided `TET4` and `TET10` meshes; where it cannot (curved `TET10` cells, a support that moves, a mesh over 60 000 cells) the interval is an estimate, the report gives the reason in `tier1_25.dual_stress.note`, and the claim is `DISCRETE_FEM_VERIFIED`. The claim stays at `UNVALIDATED` on the experimental side (ASME
    V&V 10). Specifically:

    - **The Tier 1.25 certificate bounds the strain energy, not the peak stress.** The safety factor rests on the
      peak stress of the FEM solution, which was seen to settle on finer meshes. That is strong evidence and no bound.
    - **Stress at the edge of a rigid clamp or of a loaded face is left out** where it rises without end. How the
      part is held and loaded there is for you to judge.
    - **The radius a sharp corner needs is an estimate.** It follows the limit of the check, so it only counts a load
      that comes again and again when the brief says so.
    - **Load cycles are counted on the peak von Mises stress and a median S-N curve** of smooth bars. Half of such bars
      crack earlier, and a rough, welded or rusty surface much earlier. The safety factor is there for that. Every cycle
      is the same, without overloads.
    - The model is finite-strain hyperelastic, equal to linear elasticity at small strain. There is **no plasticity,
      buckling, contact or thermal** assessment, no fatigue unless the brief says how often the load comes, and no welded
      or bolted joint model. For a slender or thin part, also run
      [Buckling and snap-through](buckling-and-snap-through.md) on the same brief.
    - The allowable stress and the material numbers are inputs you chose. FormaMech does not check them against a
      standard.
    - It is **not a regulatory certificate** and not a substitute for the sign-off your process requires. The
      Certify page's engineer sign-off is the place where a person takes that responsibility.

## 7. Related

- [Workbench](workbench.md): the pages these capabilities appear on.
- [Advanced workflows](advanced-workflows.md): the parametric 3D families the variants come from (`cad.parametric_3d_sample` draws the same ones).
- [Deterministic certification](deterministic-certification.md): what Tier 1.25 does and does not bound.
- [AI-ready agent harness](v4-agent-harness.md): budgets, the ledger and `allowed_next_actions`.
