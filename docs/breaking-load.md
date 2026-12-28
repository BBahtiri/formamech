# At which load does your part break?

A brittle part does not bend first. A cast iron bracket, a concrete beam or a ceramic holder carries its
load, and then it is in two pieces. The stress of a linear check does not tell when: at a sharp inner
corner it grows without end the finer the mesh is, and a crack that is there already makes it useless.

This analysis raises the loads of your part until it breaks. You get the breaking load, the place where
the crack starts and the way it goes through the part. It is there for materials that crack before they
yield: cast iron, concrete, ceramics, glass, brittle plastics. It also says how much a
[metal part that yields](#metal-that-yields-before-it-tears) carries at most and when it tears, and when a
cut in a [rubber part](#rubber-that-is-cut) tears on. For what stays bent after a load, see
[past yield](analyses-on-your-part.md#past-yield), and for a load that comes again and again,
[How many load cycles does your part take?](load-cycles.md)

## Run it

Mesh, supports and loads come from the [design brief](design-brief-and-part-check.md). In the Workbench,
open **Analysis**, choose *Breaking load and crack (phase field)*, leave **Run on** at *Your part* and run
it. On the command line:

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 5}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "bracket", "material": {"preset": "cast-iron-gjl-250"},
  "faces": [{"face_tag": "face-0004", "role": "clamped"},
            {"face_tag": "face-0006", "role": "loaded", "force_n": [0, -3500, 0]}]}'
formamech agent invoke multiphysics.solve_phase_field_fracture_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket"}'
```

> The part does not carry the stated load: it breaks at 0.49 times that, 1720 N. The crack starts at
> (10, 10.8, 5.47) mm, at face-0009 and face-0008. Just before it breaks it gives way 3% more than when it
> is whole.

![The breaking load of the cast iron bracket in the Workbench: the load over the travel with every solved step, and the crack inside the part](assets/workbench/workbench-breaking-load.png)

Without `workspace_dir` the same capability pulls a small built-in brick in even steps, which shows how
damage grows before you have a part.

## What the material resists a crack with

Two numbers, and they are not the yield stress:

| Number | Argument | Without it |
|---|---|---|
| Tensile strength | `tensile_strength_mpa` | Typical value, for grey cast iron and concrete in the brief |
| Fracture toughness K_Ic, as datasheets give it | `fracture_toughness_kic_mpa_sqrt_m` | The same |
| or the fracture energy G_c | `fracture_toughness_gc_n_per_mm` | The same |

For any other material the analysis asks for them. The result says which values it used and where they came
from.

**A part that is cracked already.** Set `with_crack` and give the middle of the crack, the direction
straight out of it and its radius. The breaking load then follows from the toughness alone, so the strength
can be left out. For how many load cycles it lasts below that load, see
[How many load cycles does your part take?](load-cycles.md)

## Metal that yields before it tears

A steel bracket does not snap at its yield stress. It bends, hardens and carries more, up to a highest load.
Then it necks or tears. For the metals of the design brief the analysis takes this way by itself (`ductile`),
and answers three questions: how much the part carries at most, how far it has moved by then, and where it
tears.

It needs what every datasheet says about the tensile test bar:

| Number | Argument | Without it |
|---|---|---|
| Yield stress Re or Rp0.2 | `yield_stress_mpa` | Typical value of the brief's metal |
| Tensile strength Rm | `tensile_strength_mpa` | The same |
| Elongation at break A | `elongation_at_break_percent` | The same |
| Reduction of area Z, better than A if you have it | `reduction_of_area_percent` | Three times A, at most 70 % |
| Uniform elongation Ag | `uniform_elongation_percent` | From Re / Rm |

The toughness is optional here. Five times more or less of it changed the highest load of a bracket by
0.3 %.

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir": "lug", "template": "mounting-lug", "mesh_size_mm": 5}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "lug", "material": {"preset": "steel-s355"},
  "faces": [{"face_tag": "face-0005", "role": "clamped"},
            {"face_tag": "face-0014", "role": "loaded", "force_n": [0, 0, 20000]}]}'
formamech agent invoke multiphysics.solve_phase_field_fracture_3d --workspace ./study \
  --max-call-seconds 600 --args-json '{"workspace_dir": "lug"}'
```

> The part carries at most 3.57 times the stated load, 71500 N. The loaded faces have moved by 1.37 mm then.
> From there on it moves on under less load, and after 1.93 mm it begins to tear, at (16.8, 8.68, 12.3) mm,
> at face-0014 and face-0010. It begins to yield at 1.16 times the stated load.

![The steel lug in the Workbench: the load over the travel with the highest load and the tear marked, and the ductility that each place has used](assets/workbench/workbench-metal-tears.png)

**What to trust.** This part of the analysis is a converged solve, not a verified one: that takes two sets
of notched tests that agree with it. The highest load is the firm part of the answer, unless the part tears
in a sharp inner corner. There a tear starts the earlier, the smaller the elements are, so the part is
solved on two meshes, and the result warns you when they differ by more than 10 %. Give such a corner the
radius of the real part. The movement until it tears is a guide: for notched test bars it came out at 0.8 to
1.7 times the measured one (see [below](#how-it-is-checked)).

**How it takes the datasheet.** The hardening is the one whose test bar carries Rm and begins to neck at the
uniform elongation. Then the test bar is pulled again in the computer until its neck is as thin as in the
test, and the plastic work that the metal took there is what it can take in your part. Work counts more where
the metal is pulled on all sides at once, as in a notch (`void_growth_exponent`). `critical_work_mpa` in
`settings` is that work, and `nodal_ductility_used` shows how much of it each place has used.

A run takes two to eight minutes, so on the command line give it that time with `--max-call-seconds 600`.

## Rubber that is cut

Rubber stretches to twice its length before it tears, so it is followed at large strains, with its own
stress-strain law. Materials with a Young's modulus below 100 MPa take this way by themselves
(`large_strains`). The analysis needs two things:

- **The cut** that the part has, or the largest one that an inspection may miss: `with_crack` with
  `crack_center_mm`, `crack_normal` and `crack_radius_mm`. For a straight cut in an edge, take a large radius
  and put the middle outside of the part.
- **The tear energy** as `fracture_toughness_gc_n_per_mm`. 1 N/mm is 1 kJ/m². A slow trouser test
  (ISO 34-1) gives it as twice the tearing force over the thickness.

A rubber sheet of 60 x 30 x 4 mm with a cut of 5 mm in its edge, pulled with 60 N, a tear energy of 5 N/mm:

> The cut tears on at 1.75 times the stated load, 105 N. The loaded faces have moved by 23.4 mm then.

The movement at that load is `movement_at_highest_load_mm`. The mesh has a node on every edge of its elements
here, so a run starts with `max_nodes` / 8 corners and takes three to eight minutes. On the command line, give
it that time with `--max-call-seconds 600`. The solve ends once the part carries 90 % of its highest load.
`crack_model`, `softening`, `tension_split` and `tensile_strength_mpa` are not used.

## When you know where it breaks

By itself the solver makes its mesh fine at the places that are stressed most. It first solves the whole part
with quadratic elements and averages, over the length of the crack, the energy that opens one, because a crack
feels what is around it and not the peak at one point. A sharp corner with one hot point counts for little, a
slightly lower stress over a wider area for more. Every place with at least 85 % as much as the first one is
made fine too, up to three, and the solve finds which of them gives way. `places_checked_mm` in the findings
names them.

If you know better places, from an earlier run of a similar part or from a broken one on your desk, name them
instead:

```bash
formamech agent invoke multiphysics.solve_phase_field_fracture_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket", "starts_near_mm": [[10, 10.8, 5.5]]}'
```

The small elements are put at all of them at once. The solver still finds the load and the place by itself, and
when the part is stretched more somewhere else it looks for itself after all and says so.

For many designs of one kind there is a quicker way to know the place: a
[judge of designs](judge-designs.md) names the likely places from the shape. When the project has one that knows
parts like yours, the solve starts there by itself (`judged_start`), and the result compares what the judge
expected with what the solver found.

## Reading the result

| In `findings` | Meaning |
|---|---|
| `highest_load_factor`, `highest_load_n` | The load at which the part breaks, as a multiple of yours and in newtons |
| `highest_load_known` | `false` when the solve ended before the part broke. The load is then one that it still holds |
| `breaks_suddenly` | The crack runs by itself once it goes, even if nothing moves the part further |
| `crack_starts_at_mm`, `crack_starts_at_faces` | Where it starts |
| `places_checked_mm` | The places that were nearly as stressed, at which the mesh was made fine from the start |
| `softer_at_highest_load` | How much more the part gives way just before it breaks. Near 0, nothing warns you |
| `yield_load_factor` | For metals: where the first spot begins to yield |
| `movement_at_highest_load_mm`, `plastic_strain_at_highest_load` | For metals: how far the loaded faces have moved then, and the largest plastic strain |
| `tears`, `tear_starts_load_factor`, `tear_starts_movement_mm` | For metals: whether it has torn, and when that began |
| `crack_area_mm2`, `energy_taken_n_mm` | Cracked area at the end, and the energy that took |
| `length_scale_mm`, `element_size_at_crack_mm`, `nodes` | How finely the crack was followed |
| `judged` | With a [judge of designs](judge-designs.md): the load and the places it had named, whether the load is within its band, and how far off the place was |

The Workbench draws the load over the travel with a dot for every solved step, and the crack as a surface
inside the see-through part, at the highest load, while it breaks and at the end. The damage (0 is whole, 1
is broken) and the share of the strength or of the ductility that each place has used show as colours. Both fit the mesh of the
project, so `export.vtu_or_glb_3d` and `export.usd_3d` take the files as `fields_npz`.

## When to look twice

- **The crack starts at a support.** A clamped face in the model does not give way at all, so its edge has
  more stress than the real part. The result warns you. Name the face in `intact_faces` to see where the
  part breaks otherwise. `intact_within_mm` says how near to it no crack comes. Around a bolt hole, give the
  width that the tightened bolt presses on. Without it the width is the length scale of the crack, which is
  another one on every mesh: a jet engine bracket broke at 1.29 times its load with 17 mm around the holes and
  at 1.05 times with 8 mm. So give it when you compare meshes or parts. The result warns you where more than a
  third of the part stays whole that way, and refuses where it is more than three quarters.
- **"Followed with 224 MPa".** A brittle material needs very small elements. Where `max_nodes` does not
  allow them, the crack is followed with less strength than you gave, the result says with how much, and
  the breaking load comes out too low. The bracket above breaks at 0.48 times its load with 5,000 nodes and
  at 0.495 times with 20,000. A jet engine bracket with arms of 10 to 20 mm, in the same iron, broke at 1.05
  times its load with 12,000 nodes and 104 MPa, and at 1.36 times with 60,000 nodes and its full 250 MPa.
- **"A crack is smeared over 15.5 mm".** The crack needs small elements, and `max_nodes` decides how small.
  Where its width is much for the section that it has to break through, the breaking load can come out too
  high, and the result says so. A part on two supports, which breaks in bending, is warned sooner. The notched
  mortar beam of the table below, run as a part of a project, came out at 2,020 N with 12,000 nodes
  (15.5 mm) and at 1,730 N with 40,000 (8 mm). The tests broke at 1,605 N.
- **Leave a margin.** The model has the same strength everywhere. Real cast iron, concrete and ceramics
  break at their worst flaw, and their strength scatters.

## How it works

The crack is not a gap in the mesh. A damage field, spread over a few elements, takes the stiffness away
where the energy that this sets free pays for the new crack (phase-field fracture). So the crack finds its
own start and its own way.

- **The load may go down.** Many parts snap: the longer the crack, the less load it needs. A solve that
  raises the load or the movement jumps over that. Here each step says how much energy the crack takes, and
  the load comes out. Every point of the curve is in balance.
- **The mesh gets finer ahead of the crack by itself,** at the places that are stressed most at first and
  then wherever the crack goes.
- **Cracks do not heal, and pressure does not open any.** `tension_split` says what counts as opening: the
  stretched principal directions (`spectral`), or growth in volume and shear (`volumetric_deviatoric`).
- **Three models** (`crack_model`). `cohesive`, the default, starts a crack at the tensile strength and lets
  the stress across it fade while it opens (PF-CZM), along a line, an exponential or the curve measured on
  concrete (`softening`). `at1` and `at2` are the classic brittle ones. Their strength follows from the
  length over which the crack is smeared, so they fit parts that are cracked already.

For loads or movements that are given step by step, as on the built-in brick, `method` picks how a step is
solved: displacement and damage in turn (`staggered`), or both at once by BFGS (`monolithic`). Both give the
same loads. A step that only just makes the crack run is hard on the first: on the notched plate below it did
not settle within 2,000 passes, and BFGS needed 321.

## How it is checked

| Check | Result |
|---|---|
| Notched plate in tension (1 mm, AT2, length scale 0.0075 mm), 0.0015 and 0.001 mm elements | 738 and 737 N, published 720 N |
| The same plate (length scale 0.03 mm), 10 steps of movement | Staggered 652.31 N, monolithic 652.30 N |
| L-shaped concrete panel (Winkler), cohesive | 7.3 kN, tests 6.8 to 7.6 kN |
| The same panel run as a part of a project, 12,000 and 25,000 nodes at the start | 7.4 and 7.3 kN |
| Notched mortar beam (CARPIUC), length scale 10 and 5 mm | 1,512 and 1,381 N, tests 1,605 ± 142 N |
| Strip with an edge crack, against the handbook formula | 0.97, 1.01 and 0.99 times that, with 6,000, 12,000 and 24,000 nodes |
| Wide rubber strip cut along its middle, against the energy that a sharp cut gives off | Tears on at 1.02 to 1.07 times the tear energy, on two meshes |
| Rubber sheet with a cut in its edge, against a sharp cut in a much finer mesh | 1.01 and 1.03 times the load, for cuts of 5 and 9 mm. 0.91 times with two thirds of the nodes |
| Even bar in tension | Breaks at its strength within 0.1 % |
| Even bar of metal that hardens, against its formula | Load within 0.4 % up to and past the highest one, tears just when the critical work is done |
| Tensile tests of the five metals of the brief, simulated from their datasheets | Highest stress 0.98 to 0.99 times Rm, elongation at break 0.73 to 1.01 times A |
| Seven notched test bars of two structural steels and an aluminium, from smooth test bars alone, two meshes | Tear after 0.8 to 1.7 times the measured movement |
| Steel lug with a hole, own and finer mesh | Highest loads 2.6 % apart |

Three things are not as good as the table looks. The movement until notched metal tears comes out too long for
two of the three metals: 1.0 to 1.6 times the measured one for A572 steel and 1.6 to 1.7 times for aluminium
2024, against 0.8 to 1.0 times for HPS70W steel. The tables of those tests give the movement and not the load, so the
load has only been compared with that of smooth bars. Until two such tests agree with the analysis, take the
movement as a guide. The crack in the L-shaped panel goes the right way, up and
to the side, but a little flatter than published: 165 mm from the corner it has risen 14 mm, against about
20 mm in a published run with the same length scale. And the breaking load of the mortar beam falls with a
shorter length scale, to 14 % below the mean of the tests.

The numbers are in `crack_growth_check.json`, `rubber_tearing_check.json` and `ductile_tearing_check.json`
in `docs/assets/validation`. `python scripts/verify_crack_growth.py` makes the first again in about an hour,
`python -m scripts.verify_rubber_tearing` the second in about twenty minutes, and `python -m
scripts.verify_ductile_tearing` the third in about ten. The notched steel bars are those of Kanvinde and
Deierlein (2004) as given by Pericoli and Kanvinde (2018), the aluminium ones those of González et al.
(*Metals* 14, 1103, 2024). The mortar beam is a comparison with six published tests of one shape. For your
part the result is numerically verified, not tested, and for metal that yields a converged solve only.

## What it does not cover

- Metals under shear alone, where voids do not grow: they can tear earlier than this says. The same goes for
  welds, for metal across its rolling direction, and for metals that harden with speed.
- Rubber without a cut, rubber whose tear energy depends on the speed of the tear, and rubber that softened
  under earlier loads.
- Impact. The loads rise slowly.
- The two sides of an open crack rubbing on each other.
- Wood, layered and printed parts that are weaker in one direction.
